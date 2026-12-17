# Generated from physics_suite/framework/recorder.py by tools/sync_to_repo.py; edit the source.
# source sha256: 780717f143ec49c5
"""Frame recording and the diagnostic particle video (renderer independent: works with render backend "none")."""

import torch as th

PALETTE = ["#2b7bba", "#d62728", "#ff7f0e", "#9467bd", "#7f7f7f"]
NAMES = ["in_pot", "bottom", "walls", "over_rim", "missed/above"]


class FrameRecorder:
    def __init__(self, every=1):
        self.every = max(1, int(every))
        self.frames = []  # (t_seconds, positions[n,3] cpu, extra dict)

    def maybe(self, step_idx, t, p, extra=None, force=False):
        if force or step_idx % self.every == 0:
            self.frames.append((t, p.clone(), dict(extra or {})))


def _limits(frames, container, boxes=(), pad=0.05, box_reach=0.5):
    """Axis limits covering every particle, the container and the parts of @boxes within @box_reach of the rest
    (a table top is large: show its edge near the container, not the whole table)."""
    allp = th.cat([f[1] for f in frames])
    allp = allp[th.isfinite(allp).all(dim=1)]
    lo, hi = allp.min(dim=0).values.tolist(), allp.max(dim=0).values.tolist()
    if container is not None:
        c = container
        for i, (a, b) in enumerate(((c.cx - c.R, c.cx + c.R), (c.cy - c.R, c.cy + c.R), (c.z_bot, c.z_rim))):
            lo[i], hi[i] = min(lo[i], a), max(hi[i], b)
    ref_lo, ref_hi = list(lo), list(hi)
    for b in boxes:
        for i in range(3):
            lo[i] = min(lo[i], max(float(b["lo"][i]), ref_lo[i] - box_reach))
            hi[i] = max(hi[i], min(float(b["hi"][i]), ref_hi[i] + box_reach))
    return tuple((lo[i] - pad, hi[i] + pad) for i in range(3))


def _draw(fig, axes, p, col, container, lims, title, boxes=(), palette=PALETTE, names=NAMES):
    import matplotlib.pyplot as plt

    c = container
    xl, yl, zl = lims
    for ax in axes:
        ax.clear()
    for ax, (a, b, la, lb, xn, yn) in zip(axes, ((0, 2, xl, zl, "x [m]", "z [m]"), (0, 1, xl, yl, "x [m]", "y [m]"))):
        for bx in boxes:  # supports / colliders: outline in this view
            ax.add_patch(
                plt.Rectangle(
                    (float(bx["lo"][a]), float(bx["lo"][b])),
                    float(bx["hi"][a] - bx["lo"][a]),
                    float(bx["hi"][b] - bx["lo"][b]),
                    fill=bx.get("fill", False),
                    color=bx.get("color", "#555555"),
                    alpha=bx.get("alpha", 1.0),
                    lw=1,
                    zorder=0,
                )
            )
        for k in range(len(palette)):
            m = col == k
            if m.any():
                ax.scatter(p[m, a], p[m, b], s=3, c=palette[k], label=f"{names[k]} ({int(m.sum())})")
        ax.set_xlim(*la)
        ax.set_ylim(*lb)
        # equal axes, unless the view is very flat (a wide slab with a thin water layer): then stretch it
        ax.set_aspect("equal" if (lb[1] - lb[0]) >= 0.25 * (la[1] - la[0]) else "auto")
        ax.set_xlabel(xn)
        ax.set_ylabel(yn)
    if container is not None:
        axes[0].plot([c.cx - c.R, c.cx - c.R, c.cx + c.R, c.cx + c.R], [c.z_rim, c.z_bot, c.z_bot, c.z_rim], "k-", lw=1)
        ilo, ihi = c.inner_lo, c.inner_hi
        axes[0].plot(
            [c.cx - c.inner_R, c.cx - c.inner_R, c.cx + c.inner_R, c.cx + c.inner_R],
            [ihi[2], ilo[2], ilo[2], ihi[2]],
            "k:",
            lw=0.8,
        )
        axes[0].plot([c.cx - c.R, c.cx + c.R], [c.leak_z, c.leak_z], color="#d62728", lw=0.6, ls="--")
        axes[1].add_patch(plt.Circle((c.cx, c.cy), c.R, fill=False, color="k", lw=1))
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(title)


def render(
    recorder, colour_index, container, out_dir, title_prefix, video=True, boxes=(), palette=PALETTE, names=NAMES
):
    """Writes final.png and (if @video) particles.mp4 at real-time speed. Colour = final bucket of each particle.

    @container may be None (no container outline). @boxes: list of {"lo": xyz, "hi": xyz[, "color", "fill",
    "alpha"]} drawn as outlines in both views (supports, colliders). @palette / @names: bucket colours and legend
    names indexed by @colour_index."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    frames = recorder.frames
    if not frames:
        return None
    lims = _limits(frames, container, boxes)
    style = dict(boxes=boxes, palette=palette, names=names)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    t_last, p_last, _ = frames[-1]
    _draw(
        fig, axes, p_last, colour_index[: p_last.shape[0]], container, lims, f"{title_prefix}  t={t_last:.2f}s", **style
    )
    fig.savefig(out_dir / "final.png", dpi=110)
    path = None
    if video and len(frames) > 1:
        dt_frame = (frames[-1][0] - frames[0][0]) / max(1, len(frames) - 1)
        fps = max(1, round(1.0 / dt_frame)) if dt_frame > 0 else 15
        writer = FFMpegWriter(
            fps=fps, codec="libx264", extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
        )
        path = out_dir / "particles.mp4"
        with writer.saving(fig, str(path), dpi=90):
            for t, p, extra in frames:
                ex = "  ".join(f"{k}={v}" for k, v in extra.items())
                _draw(
                    fig,
                    axes,
                    p,
                    colour_index[: p.shape[0]],
                    container,
                    lims,
                    f"{title_prefix}  t={t:5.2f}s  {ex}",
                    **style,
                )
                writer.grab_frame()
    plt.close(fig)
    return path
