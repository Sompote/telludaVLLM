//! Token sampling with vLLM's sampling parameters.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::Rng as _;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;

/// Chosen token with the data needed for logprob reporting.
pub struct Sampled {
    pub token: u32,
    /// Log-probabilities of the unmodified distribution, filled only when requested.
    pub logprobs: Option<Vec<f32>>,
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = logits.iter().map(|v| (v - mx).exp()).sum::<f32>().ln() + mx;
    logits.iter().map(|v| v - lse).collect()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

/// Samples the next token. `generated` holds the output so far and `prompt` the prompt ids.
pub fn sample(logits: &mut [f32], p: &EngineCoreSamplingParams, prompt: &[u32], generated: &[u32], rng: &mut StdRng, want_logprobs: bool) -> Sampled {
    let logprobs = want_logprobs.then(|| log_softmax(logits));

    if let Some(allowed) = &p.allowed_token_ids {
        let mut keep = vec![false; logits.len()];
        for &t in allowed {
            if let Some(k) = keep.get_mut(t as usize) {
                *k = true;
            }
        }
        for (v, k) in logits.iter_mut().zip(&keep) {
            if !k {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if let Some(bias) = &p.logit_bias {
        for (&t, &b) in bias {
            if let Some(v) = logits.get_mut(t as usize) {
                *v += b;
            }
        }
    }
    // Stop tokens stay masked until the minimum length is reached.
    if (generated.len() as u32) < p.min_tokens {
        for &t in p.all_stop_token_ids.iter().chain(p.eos_token_id.iter()) {
            if let Some(v) = logits.get_mut(t as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    // Single-token bad words. Longer sequences need the prefix to match first.
    if let Some(bad) = &p.bad_words_token_ids {
        for seq in bad {
            let Some((&last, prefix)) = seq.split_last() else { continue };
            if generated.ends_with(prefix) {
                if let Some(v) = logits.get_mut(last as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }
    if p.repetition_penalty != 1.0 {
        let mut seen = vec![false; logits.len()];
        for &t in prompt.iter().chain(generated) {
            if let Some(s) = seen.get_mut(t as usize) {
                *s = true;
            }
        }
        for (v, s) in logits.iter_mut().zip(&seen) {
            if *s {
                *v = if *v > 0.0 { *v / p.repetition_penalty } else { *v * p.repetition_penalty };
            }
        }
    }
    if p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in generated {
            *counts.entry(t).or_default() += 1;
        }
        for (t, c) in counts {
            if let Some(v) = logits.get_mut(t as usize) {
                *v -= p.frequency_penalty * c as f32 + p.presence_penalty;
            }
        }
    }

    if p.temperature < 1e-5 {
        return Sampled { token: argmax(logits), logprobs };
    }

    // Candidates sorted by logit, then top-k, min-p and top-p cuts on the tempered distribution.
    let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| (i as u32, v / p.temperature)).collect();
    if cand.is_empty() {
        return Sampled { token: argmax(logits), logprobs };
    }
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if p.top_k > 0 && (p.top_k as usize) < cand.len() {
        cand.truncate(p.top_k as usize);
    }
    let mx = cand[0].1;
    let mut probs: Vec<f32> = cand.iter().map(|c| (c.1 - mx).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= total);
    if p.min_p > 0.0 {
        let floor = probs[0] * p.min_p;
        let keep = probs.iter().take_while(|&&x| x >= floor).count().max(1);
        probs.truncate(keep);
    }
    if p.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (i, &x) in probs.iter().enumerate() {
            cum += x;
            if cum >= p.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
    }
    let total: f32 = probs.iter().sum();
    let mut r = rng.random::<f32>() * total;
    let mut pick = probs.len() - 1;
    for (i, &x) in probs.iter().enumerate() {
        if r < x {
            pick = i;
            break;
        }
        r -= x;
    }
    Sampled { token: cand[pick].0, logprobs }
}

/// Top `n` token ids by log-probability, best first.
pub fn top_n(logprobs: &[f32], n: usize) -> Vec<u32> {
    let n = n.min(logprobs.len());
    if n == 0 {
        return Vec::new();
    }
    let mut idx: Vec<u32> = (0..logprobs.len() as u32).collect();
    idx.select_nth_unstable_by(n - 1, |&a, &b| logprobs[b as usize].total_cmp(&logprobs[a as usize]));
    idx.truncate(n);
    idx.sort_unstable_by(|&a, &b| logprobs[b as usize].total_cmp(&logprobs[a as usize]));
    idx
}
