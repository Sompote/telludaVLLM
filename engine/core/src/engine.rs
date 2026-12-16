//! Engine core: request queue, continuous batching and stop handling.
//!
//! The loop mirrors vLLM's `EngineCore.step`: admit waiting requests while slots are free,
//! schedule one token for every decoding request and prompt chunks within the token budget,
//! run one batched forward pass, then sample and report.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hash::{Hash as _, Hasher as _};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use rand::SeedableRng as _;
use rand::rngs::StdRng;
use rmpv::Value;
use serde::Serialize;
use telluda_qwen4::{BatchItem, Model, SeqState, Timing};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use vllm_engine_core_client::protocol::logprobs::{MaybeWireLogprobs, WireLogprobs};
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs, StopReason, UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::stats::{PrefillStats, SchedulerStats};
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::{EngineCoreUtilityRequest, UtilityOutput, UtilityResultEnvelope};

use crate::sampler;

/// Message from the frontend to the engine thread.
pub(crate) enum EngineInput {
    Request(Box<EngineCoreRequest>),
    Abort(Vec<String>),
    Utility(EngineCoreUtilityRequest),
    StartDpWave,
}

/// One output batch for one frontend client.
pub(crate) struct EngineOutput {
    pub client_index: u32,
    pub outputs: EngineCoreOutputs,
}

#[derive(Debug, Clone)]
pub(crate) struct Limits {
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    pub max_num_batched_tokens: usize,
    /// Concurrent half-batches per step, so the GPU and the CPU work at the same time.
    pub streams: usize,
    pub seed: u64,
    pub log_requests: bool,
}

struct Request {
    id: String,
    client_index: u32,
    priority: i32,
    arrival: f64,
    prompt: Vec<u32>,
    params: EngineCoreSamplingParams,
    state: Option<SeqState>,
    prefilled: usize,
    generated: Vec<u32>,
    rng: StdRng,
    started: Instant,
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default()
}

fn utility_envelope<T: Serialize>(value: T) -> Result<UtilityResultEnvelope> {
    Ok(UtilityResultEnvelope::without_type_info(rmpv::ext::to_value(value)?))
}

fn finish_output(id: String, reason: EngineCoreFinishReason) -> EngineCoreOutput {
    EngineCoreOutput { request_id: id, finish_reason: Some(reason), ..Default::default() }
}

/// Logprob rows for one sampled token: the token itself, then the top candidates.
fn wire_logprobs(logprobs: &[f32], token: u32, num_top: usize) -> MaybeWireLogprobs {
    let top = sampler::top_n(logprobs, num_top);
    let mut ids = vec![i64::from(token)];
    let mut vals = vec![logprobs[token as usize]];
    for t in top {
        ids.push(i64::from(t));
        vals.push(logprobs[t as usize]);
    }
    let rank = 1 + logprobs.iter().filter(|&&v| v > logprobs[token as usize]).count() as i64;
    let cols = ids.len();
    MaybeWireLogprobs::Wire(Box::new(WireLogprobs {
        logprob_token_ids: WireNdArray::from_i64(vec![1, cols], ids).expect("shape matches the data"),
        logprobs: WireNdArray::from_f32(vec![1, cols], vals).expect("shape matches the data"),
        token_ranks: WireNdArray::from_i64(vec![1], vec![rank]).expect("shape matches the data"),
        cu_num_generated_tokens: None,
        cu_num_generated_tokens_tensor: None,
    }))
}

pub(crate) struct Engine {
    engine_index: u32,
    model: Arc<Model>,
    limits: Limits,
    waiting: VecDeque<Request>,
    running: Vec<Request>,
    step_counter: u64,
    timing: Timing,
}

impl Engine {
    pub fn new(engine_index: u32, model: Arc<Model>, limits: Limits) -> Self {
        Self { engine_index, model, limits, waiting: VecDeque::new(), running: Vec::new(), step_counter: 0, timing: Timing::default() }
    }

    fn idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    fn batch(&self, client_index: u32, outputs: Vec<EngineCoreOutput>) -> EngineOutput {
        let finished: BTreeSet<String> = outputs.iter().filter(|o| o.finished()).map(|o| o.request_id.clone()).collect();
        let stats = SchedulerStats {
            num_running_reqs: self.running.len() as u64,
            num_waiting_reqs: self.waiting.len() as u64,
            step_counter: self.step_counter,
            kv_cache_usage: self.running.len() as f64 / self.limits.max_num_seqs.max(1) as f64,
            ..Default::default()
        };
        EngineOutput {
            client_index,
            outputs: RequestBatchOutputs {
                engine_index: self.engine_index,
                outputs,
                scheduler_stats: Some(Box::new(stats)),
                timestamp: now_secs(),
                finished_requests: (!finished.is_empty()).then_some(finished),
                ..Default::default()
            }
            .into(),
        }
    }

    fn utility(&self, request: EngineCoreUtilityRequest) -> Result<EngineOutput> {
        debug!(call_id = %request.call_id, method = request.method_name, "utility request");
        let result = match request.method_name.as_str() {
            "get_supported_tasks" => utility_envelope(vec!["generate"]),
            "is_sleeping" => utility_envelope(false),
            "is_inference_ready" => utility_envelope(true),
            "check_health_generate" => utility_envelope("ok"),
            "reset_prefix_cache" => utility_envelope(true),
            "wake_up" => utility_envelope(true),
            "reset_mm_cache" | "reset_encoder_cache" | "profile" | "sleep" | "execute_dummy_batch" => utility_envelope(()),
            _ => utility_envelope(Value::Nil),
        }?;
        Ok(EngineOutput {
            client_index: request.client_index,
            outputs: UtilityCallOutput {
                engine_index: self.engine_index,
                timestamp: now_secs(),
                output: UtilityOutput { call_id: request.call_id, failure_message: None, result: Some(result) },
            }
            .into(),
        })
    }

    /// Handles one frontend message and returns the outputs it produces at once.
    pub fn handle_input(&mut self, input: EngineInput) -> Result<Vec<EngineOutput>> {
        match input {
            EngineInput::Request(request) => {
                let request = *request;
                let (id, client_index) = (request.request_id.clone(), request.client_index);
                let reject = |engine: &Self, reason: &str| {
                    warn!(request_id = id, reason, "request rejected");
                    Ok(vec![engine.batch(client_index, vec![finish_output(id.clone(), EngineCoreFinishReason::Error)])])
                };
                if self.running.iter().chain(&self.waiting).any(|r| r.id == id) {
                    return reject(self, "duplicate request id");
                }
                let Some(params) = request.sampling_params else { return reject(self, "no sampling parameters") };
                let Some(prompt) = request.prompt_token_ids.as_ref().and_then(|ids| ids.to_u32_vec()) else {
                    return reject(self, "no prompt token ids");
                };
                if prompt.is_empty() || prompt.len() >= self.limits.max_model_len {
                    return reject(self, "prompt length outside the context window");
                }
                if prompt.iter().any(|&t| t as usize >= self.model.hp.n_vocab) {
                    return reject(self, "prompt token outside the vocabulary");
                }
                if request.abort_immediately {
                    return Ok(vec![self.batch(client_index, vec![finish_output(id, EngineCoreFinishReason::Abort)])]);
                }
                if params.max_tokens == 0 {
                    return Ok(vec![self.batch(client_index, vec![finish_output(id, EngineCoreFinishReason::Length)])]);
                }
                let seed = params.seed.map(|s| s as u64).unwrap_or_else(|| {
                    let mut h = std::hash::DefaultHasher::new();
                    (self.limits.seed, &id, now_secs().to_bits()).hash(&mut h);
                    h.finish()
                });
                if self.limits.log_requests {
                    info!(request_id = id, prompt_len = prompt.len(), max_tokens = params.max_tokens, "request queued");
                }
                self.waiting.push_back(Request {
                    id,
                    client_index,
                    priority: request.priority,
                    arrival: request.arrival_time,
                    prompt,
                    params,
                    state: None,
                    prefilled: 0,
                    generated: Vec::new(),
                    rng: StdRng::seed_from_u64(seed),
                    started: Instant::now(),
                });
                Ok(Vec::new())
            }
            EngineInput::Abort(ids) => {
                let mut by_client: BTreeMap<u32, Vec<EngineCoreOutput>> = BTreeMap::new();
                for id in ids {
                    let found = if let Some(i) = self.running.iter().position(|r| r.id == id) {
                        Some(self.running.swap_remove(i))
                    } else {
                        self.waiting.iter().position(|r| r.id == id).and_then(|i| self.waiting.remove(i))
                    };
                    if let Some(r) = found {
                        if self.limits.log_requests {
                            info!(request_id = r.id, output_tokens = r.generated.len(), "request aborted");
                        }
                        by_client.entry(r.client_index).or_default().push(finish_output(r.id, EngineCoreFinishReason::Abort));
                    }
                }
                Ok(by_client.into_iter().map(|(c, outs)| self.batch(c, outs)).collect())
            }
            EngineInput::Utility(request) => Ok(vec![self.utility(request)?]),
            EngineInput::StartDpWave => Ok(Vec::new()),
        }
    }

    /// Moves waiting requests into free slots, lower priority value and earlier arrival first.
    fn admit(&mut self) {
        while self.running.len() < self.limits.max_num_seqs && !self.waiting.is_empty() {
            let best = (0..self.waiting.len())
                .min_by(|&a, &b| {
                    let (ra, rb) = (&self.waiting[a], &self.waiting[b]);
                    ra.priority.cmp(&rb.priority).then(ra.arrival.total_cmp(&rb.arrival))
                })
                .unwrap();
            let mut r = self.waiting.remove(best).unwrap();
            r.state = Some(self.model.new_state());
            self.running.push(r);
        }
    }

    /// One scheduling step over all running requests.
    pub fn step(&mut self) -> Result<Vec<EngineOutput>> {
        self.admit();
        if self.running.is_empty() {
            return Ok(Vec::new());
        }
        self.step_counter += 1;

        // Decoding requests take one token each. Prompt chunks share what is left of the budget.
        let n_decoding = self.running.iter().filter(|r| r.prefilled == r.prompt.len()).count();
        let mut budget = self.limits.max_num_batched_tokens.saturating_sub(n_decoding);
        let mut plan: Vec<(usize, Vec<u32>, bool)> = Vec::new();
        for (i, r) in self.running.iter().enumerate() {
            if r.prefilled == r.prompt.len() {
                plan.push((i, vec![*r.generated.last().expect("a decoding request has sampled a token")], true));
            } else if budget > 0 {
                let n = (r.prompt.len() - r.prefilled).min(budget);
                budget -= n;
                plan.push((i, r.prompt[r.prefilled..r.prefilled + n].to_vec(), r.prefilled + n == r.prompt.len()));
            }
        }

        let model = Arc::clone(&self.model);
        let logits = {
            let mut states: Vec<Option<SeqState>> = self.running.iter_mut().map(|r| r.state.take()).collect();
            let result = {
                let mut by_index: Vec<Option<&mut SeqState>> = states.iter_mut().map(|s| s.as_mut()).collect();
                let mut items: Vec<BatchItem<'_>> = plan
                    .iter()
                    .map(|(i, tokens, want)| BatchItem { state: by_index[*i].take().expect("a running request has a state"), tokens, want_logits: *want })
                    .collect();
                model.forward_streams(&mut items, self.limits.streams, &mut self.timing)
            };
            for (r, s) in self.running.iter_mut().zip(states) {
                r.state = s;
            }
            result?
        };

        let mut by_client: BTreeMap<u32, Vec<EngineCoreOutput>> = BTreeMap::new();
        let mut done: Vec<usize> = Vec::new();
        for ((i, tokens, _), logits) in plan.iter().zip(logits) {
            let r = &mut self.running[*i];
            let first = r.prefilled < r.prompt.len();
            if first {
                r.prefilled += tokens.len();
            }
            let Some(mut logits) = logits else { continue };
            let num_top = r.params.logprobs.map(|n| usize::try_from(n).unwrap_or(logits.len()));
            let s = sampler::sample(&mut logits, &r.params, &r.prompt, &r.generated, &mut r.rng, num_top.is_some());
            r.generated.push(s.token);

            // Stop rules follow vLLM's `check_stop`: EOS and stop tokens after `min_tokens`, then length.
            let n_gen = r.generated.len();
            let past_min = n_gen as u32 > r.params.min_tokens;
            let mut finish = None;
            let mut stop_reason = None;
            if past_min && Some(s.token) == r.params.eos_token_id {
                finish = Some(EngineCoreFinishReason::Stop);
            } else if past_min && r.params.stop_token_ids.contains(&s.token) {
                finish = Some(EngineCoreFinishReason::Stop);
                stop_reason = Some(StopReason::TokenId(s.token));
            } else if n_gen as u32 >= r.params.max_tokens || r.prompt.len() + n_gen >= self.limits.max_model_len {
                finish = Some(EngineCoreFinishReason::Length);
            }
            let prefill_stats = first.then(|| {
                Box::new(PrefillStats { num_prompt_tokens: r.prompt.len() as u32, num_computed_tokens: r.prompt.len() as u32, ..Default::default() })
            });
            let new_logprobs = match (&s.logprobs, num_top) {
                (Some(lp), Some(n)) => Some(wire_logprobs(lp, s.token, n)),
                _ => None,
            };
            if finish.is_some() {
                done.push(*i);
                if self.limits.log_requests {
                    let secs = r.started.elapsed().as_secs_f64();
                    info!(request_id = r.id, prompt_len = r.prompt.len(), output_tokens = n_gen, seconds = format!("{secs:.2}"), finish_reason = ?finish, "request finished");
                }
            }
            by_client.entry(r.client_index).or_default().push(EngineCoreOutput {
                request_id: r.id.clone(),
                new_token_ids: vec![s.token],
                new_logprobs,
                finish_reason: finish,
                stop_reason,
                prefill_stats,
                ..Default::default()
            });
        }
        done.sort_unstable_by(|a, b| b.cmp(a));
        for i in done {
            self.running.swap_remove(i);
        }
        Ok(by_client.into_iter().map(|(c, outs)| self.batch(c, outs)).collect())
    }
}

/// Runs the engine on its own thread until the input channel closes.
pub(crate) fn run_engine_thread(mut engine: Engine, mut input_rx: mpsc::UnboundedReceiver<EngineInput>, output_tx: mpsc::Sender<EngineOutput>) -> Result<()> {
    loop {
        if engine.idle() {
            let Some(input) = input_rx.blocking_recv() else { return Ok(()) };
            send_all(&output_tx, engine.handle_input(input)?)?;
        }
        loop {
            match input_rx.try_recv() {
                Ok(input) => send_all(&output_tx, engine.handle_input(input)?)?,
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => return Ok(()),
            }
        }
        send_all(&output_tx, engine.step()?)?;
    }
}

fn send_all(output_tx: &mpsc::Sender<EngineOutput>, outputs: Vec<EngineOutput>) -> Result<()> {
    for output in outputs {
        output_tx.blocking_send(output).map_err(|_| anyhow!("engine IO task shut down"))?;
    }
    Ok(())
}
