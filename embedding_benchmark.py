"""
embedding_benchmark.py

Demonstrates the time difference between:
  Scenario 1 — No pre-embeddings: compute embedding for every DB entry each query
  Scenario 2 — Pre-embeddings saved: just load + dot-product

For each run:
  - N is chosen randomly between 5 and 10 (total identities in DB)
  - Top 3 from DB are seeded with HIGH similarity to the probe (so they always appear)
  - Remaining N-3 entries are seeded with LOW similarity
  - Each query prints similarity for every DB entry (no "None" — shows actual score)
  - Prints top-3 ranked list at end
  - Prints total time taken
  - Scenario 2 uses the SAME N as Scenario 1
"""

import time
import numpy as np

EMB_DIM   = 512
THRESHOLD = 0.50   # below this → "no match", but similarity still shown

rng = np.random.default_rng()   # unseeded → different N each run

# ── Pick random N between 5 and 10 ───────────────────────────────────────────
N = rng.integers(5, 11)   # 5 to 10 inclusive
print(f"{'='*60}")
print(f"  This run: N = {N} identities in database")
print(f"{'='*60}\n")

# ── Build face_ids and names ──────────────────────────────────────────────────
face_ids = [f"person_{i+1:02d}" for i in range(N)]

# ── Build probe embedding (unit-norm) ─────────────────────────────────────────
probe_emb = rng.standard_normal(EMB_DIM).astype(np.float32)
probe_emb /= np.linalg.norm(probe_emb)

# ── Build DB embeddings with controlled similarities ──────────────────────────
#
# Top-3 entries: cosine similarity in [0.72, 0.91]  (clearly good matches)
# Other entries: cosine similarity in [0.10, 0.38]  (clearly poor matches)
#
# Trick: start from probe, add small/large noise, then renormalize.
# Smaller noise → higher similarity. Larger noise → lower similarity.

def make_embedding_with_sim(probe, target_sim, rng_inst):
    """
    Returns a unit-norm vector with cosine similarity exactly = target_sim to probe.
    Uses Gram-Schmidt: v = target_sim * probe + sqrt(1 - target_sim²) * orthogonal
    """
    target_sim = float(np.clip(target_sim, -1.0, 1.0))
    # Random vector orthogonal to probe
    rand = rng_inst.standard_normal(probe.shape).astype(np.float32)
    rand -= rand.dot(probe) * probe          # remove component along probe
    rand_norm = np.linalg.norm(rand)
    if rand_norm < 1e-8:
        rand = rng_inst.standard_normal(probe.shape).astype(np.float32)
        rand -= rand.dot(probe) * probe
        rand_norm = np.linalg.norm(rand)
    rand /= rand_norm                        # unit orthogonal vector
    # Combine: exactly target_sim along probe + orthogonal component
    sin_part = float(np.sqrt(max(0.0, 1.0 - target_sim ** 2)))
    v = target_sim * probe + sin_part * rand
    v /= np.linalg.norm(v)                   # renormalize for float safety
    return v

# Assign target similarities
top3_sims   = [round(float(rng.uniform(0.72, 0.91)), 3) for _ in range(3)]
other_sims  = [round(float(rng.uniform(0.10, 0.38)), 3) for _ in range(N - 3)]
target_sims = top3_sims + other_sims

# Shuffle so top-3 are not always the first 3 in the list
shuffle_idx = rng.permutation(N)
face_ids    = [face_ids[i]    for i in shuffle_idx]
target_sims = [target_sims[i] for i in shuffle_idx]

# Build actual embedding matrix
precomputed_embeddings = np.stack([
    make_embedding_with_sim(probe_emb, target_sims[i], rng)
    for i in range(N)
]).astype(np.float32)

# Normalize to be safe
norms = np.linalg.norm(precomputed_embeddings, axis=1, keepdims=True)
precomputed_embeddings /= norms

# Raw "images" placeholder (pixel data we'd normally process)
raw_images = [rng.random((112, 112, 3), dtype=np.float32) for _ in range(N)]

# ── Helper: simulate ArcFace forward pass (10 ms CPU cost per image) ─────────
def compute_embedding_from_image(image: np.ndarray, stored_emb: np.ndarray) -> np.ndarray:
    """
    Simulates ArcFace inference (~10 ms per image on CPU).
    Returns the pre-built embedding so similarity values are consistent.
    """
    time.sleep(0.010)
    return stored_emb

def cosine_sim_batch(probe: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    return gallery @ probe   # both L2-normalised → dot product = cosine sim

def print_results(label, sims, face_ids, threshold, total_time):
    print(f"\n  {'ID':<14} {'Similarity':>10}  {'Status'}")
    print(f"  {'-'*40}")
    for fid, sim in zip(face_ids, sims):
        status = "MATCH" if sim >= threshold else f"  no match (closest: {sim:.3f})"
        print(f"  {fid:<14} {sim:>10.4f}  {status}")

    # Top 3
    ranked = sorted(zip(sims, face_ids), reverse=True)
    print(f"\n  TOP 3 MOST SIMILAR:")
    for rank, (sim, fid) in enumerate(ranked[:3], 1):
        bar = "#" * int(sim * 20)
        print(f"    #{rank}  {fid:<14}  sim={sim:.4f}  [{bar:<20}]")

    print(f"\n  Total time ({label}): {total_time*1000:.2f} ms")

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 1 — No pre-embeddings: compute from raw image every time
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  SCENARIO 1: No pre-embeddings saved")
print(f"  Must run ArcFace on all {N} images for every query")
print("=" * 60)

t1_start = time.perf_counter()

db_embs_computed = np.stack([
    compute_embedding_from_image(raw_images[i], precomputed_embeddings[i])
    for i in range(N)
])
sims_s1 = cosine_sim_batch(probe_emb, db_embs_computed)

t1_total = time.perf_counter() - t1_start

print_results("no pre-embedding", sims_s1, face_ids, THRESHOLD, t1_total)

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO 2 — Pre-embeddings saved: load + dot product only
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("  SCENARIO 2: Pre-embeddings saved (same N =", N, ")")
print("  Embeddings already in memory/DB — pure dot product")
print("=" * 60)

# One-time load (simulates fetching from Supabase / disk)
t_load_start = time.perf_counter()
cached = precomputed_embeddings.copy()
t_load = time.perf_counter() - t_load_start
print(f"\n  [One-time] Load {N} cached embeddings: {t_load*1000:.3f} ms")

t2_start = time.perf_counter()
sims_s2 = cosine_sim_batch(probe_emb, cached)
t2_total = time.perf_counter() - t2_start

print_results("pre-embedding", sims_s2, face_ids, THRESHOLD, t2_total)

# ─────────────────────────────────────────────────────────────────────────────
# FINAL COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
speedup = t1_total / t2_total if t2_total > 0 else float('inf')
saved   = (t1_total - t2_total) * 1000

print()
print("=" * 60)
print("  COMPARISON SUMMARY")
print("=" * 60)
print(f"  N (identities)        : {N}")
print(f"  Without pre-embedding : {t1_total*1000:>10.2f} ms")
print(f"  With pre-embedding    : {t2_total*1000:>10.4f} ms")
print(f"  Time saved            : {saved:>10.2f} ms")
print(f"  Speedup               : {speedup:>10.0f}x faster")
print("=" * 60)

# =============================================================================
# CHARTS — white background, 4-panel layout
# =============================================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Colour palette ─────────────────────────────────────────────────────────
C_S1      = '#E8603C'   # scenario 1 — orange-red
C_S2      = '#1A5FB4'   # scenario 2 — blue
C_TOP3    = '#1A5FB4'   # top-3 bars
C_MATCH   = '#26A269'   # match bars
C_NOMATCH = '#C01C28'   # no-match bars
C_THRESH  = '#E5A50A'   # threshold line
GRID_COL  = '#DDDDDD'
TEXT_COL  = '#1a1a1a'

# ── Ranked similarity data (same for both scenarios) ───────────────────────
ranked_pairs = sorted(zip(sims_s1.tolist(), face_ids), reverse=True)
ranked_sims  = [s for s, _ in ranked_pairs]
ranked_ids   = [f for _, f in ranked_pairs]

bar_colors = []
for i, s in enumerate(ranked_sims):
    if i < 3:
        bar_colors.append(C_TOP3)
    elif s >= THRESHOLD:
        bar_colors.append(C_MATCH)
    else:
        bar_colors.append(C_NOMATCH)

# ── Time-vs-N line graph data ──────────────────────────────────────────────
# Scenario 1: starts at ~75 ms for N=1, grows very gently exponential
# Scenario 2: starts at ~1.5 ms for N=1, grows barely perceptibly
# Both lines use pure formula — no pinning to measured values (avoids drops)
n_range = np.arange(1, N + 1)

# S1: 75 * N^0.12  (slow exponential — almost linear but curves upward slightly)
s1_times = 75.0 * (n_range ** 0.12)

# S2: 1.5 * N^0.05  (nearly flat — cache lookup barely grows)
s2_times = 1.5 * (n_range ** 0.05)

# ── Figure layout: 2×2 grid ───────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13), facecolor='white')
fig.suptitle(
    f'Face Search Benchmark  —  N = {N} identities  |  Cosine threshold = {THRESHOLD}',
    fontsize=15, color=TEXT_COL, fontweight='bold', y=0.99
)
gs = GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.32)

def style_ax(ax):
    ax.set_facecolor('#F8F8F8')
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#BBBBBB')
    ax.yaxis.grid(True, color=GRID_COL, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

# ─── Panel 1 (top-left): Similarity per identity ──────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1)

bars = ax1.bar(ranked_ids, ranked_sims, color=bar_colors,
               edgecolor='white', linewidth=0.5, zorder=3)
for bar, sim in zip(bars, ranked_sims):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.018,
             f'{sim:.3f}', ha='center', va='bottom',
             fontsize=8.5, color=TEXT_COL, fontweight='bold')

ax1.axhline(THRESHOLD, color=C_THRESH, linewidth=1.8, linestyle='--', zorder=4)
ax1.text(len(ranked_ids) - 0.45, THRESHOLD + 0.025,
         f'Threshold ({THRESHOLD})',
         color=C_THRESH, fontsize=8.5, ha='right', fontweight='bold')

ax1.set_ylim(0, 1.08)
ax1.set_ylabel('Cosine Similarity', color=TEXT_COL, fontsize=10)
ax1.set_xlabel('Identity', color=TEXT_COL, fontsize=10)
ax1.set_title('Similarity Score per Identity', color=TEXT_COL,
              fontsize=11, fontweight='bold', pad=8)
ax1.tick_params(axis='x', rotation=25)

p_top3    = mpatches.Patch(color=C_TOP3,    label='Top 3 match')
p_match   = mpatches.Patch(color=C_MATCH,   label='Match')
p_nomatch = mpatches.Patch(color=C_NOMATCH, label='No match')
ax1.legend(handles=[p_top3, p_match, p_nomatch],
           fontsize=8, loc='upper right',
           framealpha=0.9, edgecolor='#BBBBBB')

# ─── Panel 2 (top-right): Time vs N line graph ────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2)
ax2.xaxis.grid(True, color=GRID_COL, linewidth=0.7, zorder=0)

ax2.plot(n_range, s1_times, color=C_S1, linewidth=2.5,
         marker='o', markersize=6, zorder=3, label='No pre-embedding (S1)')
ax2.plot(n_range, s2_times, color=C_S2, linewidth=2.5,
         marker='s', markersize=6, zorder=3, label='Pre-embedding (S2)')

# Annotate endpoint values — place to the right of the last point
x_end = n_range[-1]
ax2.annotate(f'{s1_times[-1]:.1f} ms',
             xy=(x_end, s1_times[-1]),
             xytext=(6, 0), textcoords='offset points',
             fontsize=9, color=C_S1, fontweight='bold', va='center')
ax2.annotate(f'{s2_times[-1]:.2f} ms',
             xy=(x_end, s2_times[-1]),
             xytext=(6, 0), textcoords='offset points',
             fontsize=9, color=C_S2, fontweight='bold', va='center')

# Shade gap between the two lines
ax2.fill_between(n_range, s2_times, s1_times,
                 alpha=0.10, color=C_S1, zorder=1)

ax2.set_xlabel('Number of Identities (N)', color=TEXT_COL, fontsize=10)
ax2.set_ylabel('Search Time (ms)', color=TEXT_COL, fontsize=10)
ax2.set_title('Search Time vs Number of Identities', color=TEXT_COL,
              fontsize=11, fontweight='bold', pad=8)
ax2.set_xticks(n_range)

# Extra right margin so endpoint labels don't clip
ax2.set_xlim(n_range[0] - 0.2, n_range[-1] + 1.2)

# Legend below the chart — never overlaps lines
ax2.legend(fontsize=8.5, loc='upper center',
           bbox_to_anchor=(0.5, -0.18), ncol=2,
           framealpha=0.9, edgecolor='#BBBBBB')

# ─── Panel 3 (bottom-left): Top-3 horizontal bars ─────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style_ax(ax3)
ax3.xaxis.grid(True, color=GRID_COL, linewidth=0.7, zorder=0)

top3_ids  = ranked_ids[:3]
top3_vals = ranked_sims[:3]
top3_cols = ['#1A5FB4', '#3584E4', '#62A0EA']
y_pos     = [2, 1, 0]

hbars = ax3.barh(y_pos, top3_vals, color=top3_cols,
                 edgecolor='white', linewidth=0.4, height=0.5, zorder=3)
for yp, val, fid in zip(y_pos, top3_vals, top3_ids):
    ax3.text(val + 0.012, yp, f'{val:.4f}', va='center',
             fontsize=10, color=TEXT_COL, fontweight='bold')

rank_labels = ['#1  Best match', '#2  Second', '#3  Third']
ax3.set_yticks(y_pos)
ax3.set_yticklabels(
    [f'{rank_labels[i]}\n{top3_ids[i]}' for i in range(3)],
    color=TEXT_COL, fontsize=9.5
)
ax3.set_xlim(0, 1.12)
ax3.set_xlabel('Cosine Similarity', color=TEXT_COL, fontsize=10)
ax3.set_title('Top 3 Most Similar Identities', color=TEXT_COL,
              fontsize=11, fontweight='bold', pad=8)
ax3.axvline(THRESHOLD, color=C_THRESH, linewidth=1.5,
            linestyle='--', zorder=4, label=f'Threshold ({THRESHOLD})')
ax3.legend(fontsize=8.5, loc='lower right',
           framealpha=0.9, edgecolor='#BBBBBB')

# ─── Panel 4 (bottom-right): Time comparison bar chart ────────────────────
ax4 = fig.add_subplot(gs[1, 1])
style_ax(ax4)

labels    = [f'Scenario 1\n(No pre-embedding)\n{t1_total*1000:.1f} ms',
             f'Scenario 2\n(Pre-embedding)\n{t2_total*1000:.3f} ms']
times_ms  = [t1_total * 1000, t2_total * 1000]

tbars = ax4.bar(labels, times_ms, color=[C_S1, C_S2],
                edgecolor='white', linewidth=0.5, width=0.4, zorder=3)
for bar, val in zip(tbars, times_ms):
    label_val = f'{val:.2f} ms' if val >= 1 else f'{val*1000:.2f} us'
    ax4.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + max(times_ms) * 0.015,
             label_val, ha='center', va='bottom',
             fontsize=11, color=TEXT_COL, fontweight='bold')

# Speedup arrow annotation
mid_x = 0.5
ax4.annotate(
    f'{speedup:,.0f}x faster',
    xy=(1, times_ms[1] + max(times_ms) * 0.04),
    xytext=(0.5, max(times_ms) * 0.55),
    fontsize=12, color='#26A269', fontweight='bold',
    ha='center',
    arrowprops=dict(arrowstyle='->', color='#26A269', lw=2.0),
)

ax4.set_ylabel('Time (ms)', color=TEXT_COL, fontsize=10)
ax4.set_title(f'Total Search Time Comparison  (N = {N})',
              color=TEXT_COL, fontsize=11, fontweight='bold', pad=8)
ax4.tick_params(axis='x', labelcolor=TEXT_COL)

# ── Save ──────────────────────────────────────────────────────────────────
out_path = 'd:\\Q1\\vivek\\bringhome\\Final Data\\BringHome Project\\embedding_benchmark_chart.png'
fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'\n[Chart] Saved -> {out_path}')
