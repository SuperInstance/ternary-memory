use std::collections::VecDeque;
use ternary_memory::*;

fn rng(x: &mut u64) -> u64 {
    *x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
    *x >> 33
}

#[test]
fn merge_keeps_the_spread() {
    let mut x = 1;
    for _ in 0..2000 {
        let (mut a, mut b) = (LongTermMemory::new(), LongTermMemory::new());
        let mut all = Vec::new();
        for m in [&mut a, &mut b] {
            for _ in 0..1 + rng(&mut x) % 5 {
                let v = (rng(&mut x) % 21) as f64 - 10.0;
                m.observe("x", v);
                all.push(v);
            }
        }
        a.merge(&b);
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        let var = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / all.len() as f64;
        let s = a.get("x").unwrap();
        assert_eq!(s.count, all.len() as u64);
        assert!((s.mean_outcome - mean).abs() < 1e-9, "{all:?}");
        assert!((s.std_dev() - var.sqrt()).abs() < 1e-9, "{all:?}");
    }
}

/// The ring against a plain queue, with drains that keep some entries.
#[test]
fn short_term_keeps_age_order_through_drains() {
    let mut x = 7;
    for _ in 0..3000 {
        let cap = (rng(&mut x) % 5) as usize;
        let mut stm = ShortTermMemory::with_capacity(cap);
        let mut model: VecDeque<u64> = VecDeque::new();
        let mut log = Vec::new();
        for t in 0..20 {
            let op = rng(&mut x) % 6;
            log.push(op);
            match op {
                0 => {
                    let got: Vec<u64> = stm.drain().iter().map(|d| d.tick).collect();
                    let want: Vec<u64> = model.drain(..).collect();
                    assert_eq!(got, want, "cap {cap} {log:?}");
                }
                1 => {
                    MemoryConsolidation::new().consolidate_selective(
                        &mut stm,
                        &mut LongTermMemory::new(),
                        &mut EpisodicMemory::new(8),
                        |d| d.tick % 2 == 0,
                    );
                    model.retain(|t| t % 2 != 0);
                }
                _ => {
                    stm.store(Decision::new("a", 0.0, t));
                    model.push_back(t);
                    while model.len() > cap {
                        model.pop_front();
                    }
                }
            }
            let got: Vec<u64> = stm.recall().iter().map(|e| e.decision.tick).collect();
            let want: Vec<u64> = model.iter().rev().copied().collect();
            assert_eq!(got, want, "cap {cap} {log:?}");
        }
    }
}

#[test]
fn consolidation_after_wraparound_evicts_the_oldest_episode() {
    let mut stm = ShortTermMemory::with_capacity(2);
    for t in 0..3 {
        stm.store(Decision::new("a", 1.0, t));
    }
    let mut ep = EpisodicMemory::new(1);
    MemoryConsolidation::new().consolidate(&mut stm, &mut LongTermMemory::new(), &mut ep);
    assert_eq!(ep.recall_all()[0].tick, 2);
}

#[test]
fn a_huge_episode_limit_does_not_allocate_up_front() {
    let mut ep = EpisodicMemory::new(usize::MAX);
    ep.store(Episode::new("x", EpisodeKind::Surprise, 0, 0.0));
    assert_eq!(ep.len(), 1);
}

#[test]
fn zero_capacity_is_a_no_op() {
    ShortTermMemory::with_capacity(0).store(Decision::new("a", 0.0, 0));
    EpisodicMemory::new(0).store(Episode::new("x", EpisodeKind::Surprise, 0, 0.0));
}
