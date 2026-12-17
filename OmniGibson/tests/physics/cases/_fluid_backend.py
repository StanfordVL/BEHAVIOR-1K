# Generated from physics_suite/cases/_fluid_backend.py by tools/sync_to_repo.py; edit the source.
# source sha256: 10f24c46eb87bd4b
"""Backend adapter for the liquid cases F4, F4b, F5, F6 (TEST_PLAN.md section 4.8: run on PhysX as the reference).

No @case here. Heavy imports stay inside functions.

    add_driven_container(...)  a container that a script moves, created the way each backend needs
    make_driver(obj)           per-physics-substep kinematic drive with one interface on both backends
    SupportForce(pot, support) signed vertical contact force on @pot from @support, sampled every physics substep
    ExitZ(tracker)             classify each exit from a SpillTracker by WHERE the particle left (z at its first
                               sample outside), not by its history (SpillTracker.rimmed is sticky; review F4 minor)
    water_density(system)      the density the backend gives the water (kg/m^3)
"""

import math

import torch as th


def backend_name():
    from omnigibson.macros import gm

    return gm.PHYSICS_BACKEND


# ---------------------------------------------------------------- driven container
def add_driven_container(env, name, category, model, position, abilities=None):
    """Add a container that will be moved by a scripted drive (sim must be stopped).
    Newton: a normal object whose root link gets physics:kinematicEnabled (_lib.liquid_motion).
    PhysX: a normal (dynamic) object; PhysxDrivenContainer makes it heavy and weightless after play and drives it by
    velocity (see there)."""
    from _lib import liquid_motion as LM
    from _lib import scene as S

    obj = S.add_object(env, name, category, model, position, abilities=abilities)
    if backend_name() == "newton":
        LM.KinematicDriver.make_kinematic_before_play(obj)
    return obj


class PhysxDrivenContainer:
    """Same interface as _lib.liquid_motion.KinematicDriver, on PhysX.

    Why not a PhysX kinematic body: OmniGibson's kinematic_only objects are static colliders (rigidBodyEnabled=False,
    RigidKinematicPrim) that can only be teleported, and a container with a 'fillable' meta link is a PhysX
    articulation, whose links PhysX refuses to make kinematic ('Cannot set kinematic target on articulation link').
    So the container stays a dynamic articulation, made weightless (gravity off) and heavy (@mass_kg on the root
    link, so the water's push moves it by well under a millimetre per substep), and before EVERY physics substep its
    root velocity is set to carry it from where it is now to pose(t + dt) within that substep (a velocity servo, through
    a private PhysX tensor articulation view). Water and rigid bodies see a moving collider with the right velocity, not
    a teleport. Tracking error (where it is vs where it was sent) is recorded every substep."""

    def __init__(self, obj, mass_kg=200.0):
        import omnigibson as og
        from _lib.liquid_motion import qconj, qmat, qmul

        self.obj = obj
        self.dt = og.sim.get_physics_dt()
        self.device = og.sim.device
        obj.disable_gravity()
        self._inertia_scaled = None
        obj.sleep_threshold = 0.0
        self.mass_kg = float(mass_kg)
        self._sv = None
        self.view = None
        self.n_skipped = 0
        self.idx = th.tensor([0], dtype=th.int32, device=self.device)
        pl, ql = [t.double().cpu() for t in obj.root_link.get_position_orientation()]
        p0, q0 = [t.double().cpu() for t in obj.get_position_orientation()]
        self.rel = (((pl - p0) @ qmat(q0)), qmul(qconj(q0), ql))  # root link pose in the object frame
        self.com_local = obj.root_link.center_of_mass.double().cpu()
        self.pose_fn = None
        self.t = 0.0
        self.sub = None
        self.err_pos_max = 0.0
        self.err_ang_max = 0.0
        self.last_cmd = None
        self.n_applied = 0

    def _ensure_view(self):
        """Private PhysX tensor simulation view (OmniGibson re-creates its own when objects / particles are added,
        which invalidates views made from it); re-created whenever it is no longer valid."""
        import omni.physics.tensors as opt
        import omnigibson.lazy as lazy

        if self.view is not None:
            try:
                if bool(self._sv.is_valid) and self.view.count == 1:
                    return
            except Exception:  # noqa: BLE001
                pass
        stage_id = lazy.isaacsim.core.utils.stage.get_current_stage_id()
        self._sv = opt.create_simulation_view("torch", stage_id=stage_id)
        self._sv.set_subspace_roots("/")
        v = self._sv.create_articulation_view([self.obj.articulation_root_path])
        try:
            self.view = v if v.count == 1 else None
        except Exception:  # noqa: BLE001
            self.view = None
        if self.view is not None and self._inertia_scaled is None:
            # heavy root link: mass AND inertia scaled by the same factor (PhysX set_masses leaves inertia alone)
            m = self.view.get_masses().clone()
            inertia = self.view.get_inertias().clone()
            idx = th.tensor([0], dtype=th.int32, device=m.device)
            f = self.mass_kg / float(m[0, 0])
            m[0, 0] = self.mass_kg
            inertia[0, 0] = inertia[0, 0] * f
            self.view.set_masses(m, idx)
            self.view.set_inertias(inertia, idx)
            self._inertia_scaled = f

    def is_kinematic(self):
        """Driven every substep (velocity servo); the flag the tracking check wants."""
        return self.n_applied > 0

    def install(self, pose_fn):
        import omni.physx

        self.pose_fn = pose_fn
        self.t = 0.0
        self.last_cmd = None
        if self.sub is None:
            self.sub = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
                lambda dt: self.apply(), pre_step=True, order=5
            )

    def uninstall(self):
        self.sub = None  # dropping the subscription handle unsubscribes

    def _root_now(self):
        tf = self.view.get_root_transforms()[0].double().cpu()
        return tf[:3], tf[3:7]

    def current_pose(self):
        """Object pose recovered from the root link's PhysX transform."""
        from _lib.liquid_motion import qconj, qmat, qmul

        self._ensure_view()
        if self.view is None:
            p, q = self.obj.get_position_orientation()
            return p.double().cpu(), q.double().cpu()
        pl, ql = self._root_now()
        dp, dq = self.rel
        q = qmul(ql, qconj(dq))
        q = q / q.norm()
        return pl - qmat(q) @ dp, q

    def _root_target(self, p, q):
        from _lib.liquid_motion import qmat, qmul

        dp, dq = self.rel
        return p + qmat(q) @ dp, qmul(q, dq)

    def apply(self):
        from _lib.liquid_motion import qangle_deg, qconj, qmat, qmul

        if self.pose_fn is None:
            return
        self._ensure_view()
        if self.view is None:
            self.n_skipped += 1
            if self.n_skipped > 20:
                raise RuntimeError(f"PhysxDrivenContainer: no articulation view for {self.obj.articulation_root_path}")
            self.t += self.dt
            return
        pl, ql = self._root_now()
        if self.last_cmd is not None:
            p_want, q_want = self.last_cmd
            self.err_pos_max = max(self.err_pos_max, float((pl - p_want).norm()))
            self.err_ang_max = max(self.err_ang_max, qangle_deg(ql / ql.norm(), q_want))
        p1, q1 = self.pose_fn(self.t + self.dt)
        p1, q1 = self._root_target(th.as_tensor(p1, dtype=th.float64), th.as_tensor(q1, dtype=th.float64))
        # angular velocity carrying ql to q1 in one substep
        dq = qmul(q1, qconj(ql / ql.norm()))
        if dq[3] < 0:
            dq = -dq
        ang = 2 * math.atan2(float(dq[:3].norm()), float(dq[3]))
        w = (dq[:3] / dq[:3].norm() * ang / self.dt) if ang > 1e-12 else th.zeros(3, dtype=th.float64)
        # linear velocity of the centre of mass carrying it to its target position
        com_now = pl + qmat(ql) @ self.com_local
        com_1 = p1 + qmat(q1) @ self.com_local
        v = (com_1 - com_now) / self.dt
        self.view.set_root_velocities(th.cat([v, w]).float().unsqueeze(0).to(self.device), self.idx)
        self.last_cmd = (p1, q1)
        self.t += self.dt
        self.n_applied += 1

    def tracking_error(self):
        return {
            "pos_m_max": self.err_pos_max,
            "ang_deg_max": self.err_ang_max,
            "substeps": self.n_applied,
            "substeps_skipped_no_view": self.n_skipped,
            "drive": "velocity servo, gravity off",
            "mass_kg": self.mass_kg,
            "mass_inertia_scale": self._inertia_scaled,
        }


class _NewtonDriver:
    """_lib.liquid_motion.KinematicDriver plus current_pose()."""

    def __init__(self, obj):
        from _lib import liquid_motion as LM

        self._d = LM.KinematicDriver(obj)
        self.obj = obj

    def __getattr__(self, k):
        return getattr(self._d, k)

    def current_pose(self):
        """The container's pose at the CURRENT physics time (KinematicDriver.current_pose): the commanded pose at the
        driver's time, not the body pose OmniGibson reads back, which lags one substep (the body sits at the pose
        written before the last substep while the particles were integrated through it; fluid review B1/B2:
        F4b read 0.75 v0)."""
        return self._d.current_pose()


def make_driver(obj):
    return _NewtonDriver(obj) if backend_name() == "newton" else PhysxDrivenContainer(obj)


def tracking_check(ctx, drv, theta_end_deg=None, expected_substeps=None):
    """Check of the test apparatus (the drive), not of the physics, recorded with ctx.apparatus (an H rule
    `A:kinematic_tracking`: a broken drive is a loud FAIL, never INVALID; allowed after begin_scoring): the body is
    kinematic and sat where it was told every substep; the drive is still installed (Newton: OmniGibson resetting its
    pre-step callback would silently stop it); optionally the number of driven substeps is the expected one and the
    final tilt equals the commanded one (S.tilt_deg reads OmniGibson's pose)."""
    from _lib import scene as S

    trk = drv.tracking_error()
    trk["kinematic_flag"] = drv.is_kinematic()
    ok = trk["kinematic_flag"] and trk["substeps"] > 0 and trk["pos_m_max"] < 0.002 and trk["ang_deg_max"] < 0.5
    if hasattr(drv, "intact"):  # Newton (KinematicDriver); the PhysX servo is a PhysX step subscription
        trk["drive_intact"] = drv.intact()
        ok = ok and trk["drive_intact"] is True
    if expected_substeps is not None:
        trk["substeps_expected"] = int(expected_substeps)
        ok = ok and trk["substeps"] == int(expected_substeps)
    if theta_end_deg is not None:
        trk["tilt_end_deg"] = S.tilt_deg(drv.obj)
        trk["tilt_end_commanded_deg"] = theta_end_deg
        ok = ok and abs(trk["tilt_end_deg"] - theta_end_deg) < 0.5
    ctx.apparatus("kinematic_tracking", ok, trk)
    return trk


# ---------------------------------------------------------------- support force
class SupportForce:
    """Signed vertical contact force exerted ON @pot BY @support (support pushes up: positive), summed over all
    contacts between their bodies, sampled after EVERY physics substep (no aliasing with the 4 substeps per step).
    Newton: rigid contact forces of MuJoCo's contact solve (NewtonBackend._contact_matrix_data(): force on body0 of
    shape0 by body1). PhysX: the contact force matrix of OmniGibson's RigidContactAPI contact view (rows: contact
    reporting dynamic links, columns: filter bodies)."""

    def __init__(self, pot, support):
        import omnigibson as og

        self.pot, self.sup = pot, support
        self.backend = og.sim.physics_backend
        self.samples = []
        self.n_contacts = []
        self.recording = True
        if backend_name() == "newton":
            self.pot_ids = self._newton_ids(pot)
            self.sup_ids = self._newton_ids(support)
            orig = self.backend._post_step_cb

            def cb():
                if orig is not None:
                    orig()
                self._sample_newton()

            self.backend._post_step_cb = cb
        else:
            import omni.physx
            from omnigibson.utils.usd_utils import RigidContactAPI

            self.rca = RigidContactAPI
            self._index()
            if not self.rows or not self.cols:
                raise RuntimeError(f"SupportForce: pot rows {self.rows}, support cols {self.cols} in RigidContactAPI")
            self.sub = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
                lambda dt: self._sample_physx(dt), pre_step=False, order=20
            )

    def _index(self):
        """Row / column indices of the pot's and the support's links in OmniGibson's contact view (re-read every
        sample: adding particles makes OmniGibson rebuild its views)."""
        r, c = self.rca._PATH_TO_ROW_IDX[0], self.rca._PATH_TO_COL_IDX[0]
        self.rows = [r[lk.prim_path] for lk in self.pot.links.values() if lk.prim_path in r]
        self.cols = [c[lk.prim_path] for lk in self.sup.links.values() if lk.prim_path in c]

    def wake(self):
        """PhysX reports no contacts for a sleeping body, and a sleep threshold written to USD while playing does
        not reach the running simulation (measured: the force read 0 N once the empty pot fell asleep). Call before
        every og.sim.step() (the wake counter outlasts a step)."""
        if backend_name() == "physx":
            self.pot.wake()

    def _newton_ids(self, obj):
        ids = []
        for link in obj.links.values():
            i = self.backend._path_body_map.get(link.prim_path)
            if i is not None:
                ids.append(int(i))
        return ids

    def _sample_newton(self):
        if not self.recording:
            return
        data = self.backend._contact_matrix_data()
        if data is None:
            self.samples.append(None)
            self.n_contacts.append(0)
            return
        s0, s1, f = data
        if len(s0) == 0:
            self.samples.append(0.0)
            self.n_contacts.append(0)
            return
        sb = th.as_tensor(self.backend._model.shape_body.numpy(), device=s0.device).long()
        b0, b1 = sb[s0], sb[s1]
        n = int(sb.max().item()) + 2
        pot = th.zeros(n, dtype=th.bool, device=s0.device)
        sup = th.zeros_like(pot)
        pot[th.tensor(self.pot_ids, device=s0.device) + 1] = True
        sup[th.tensor(self.sup_ids, device=s0.device) + 1] = True
        fwd = pot[b0 + 1] & sup[b1 + 1]  # force on the pot (body0) by the support
        rev = sup[b0 + 1] & pot[b1 + 1]  # force on the support by the pot: negate
        self.samples.append(float(f[fwd, 2].sum() - f[rev, 2].sum()))
        self.n_contacts.append(int(fwd.sum() + rev.sum()))

    def _sample_physx(self, dt):
        """Reads the substep's force matrix that OmniGibson's own post-step hook (RigidContactAPI.read_from_physx,
        which runs before this callback) has just fetched into RigidContactAPI._PENDING_IMPULSES."""
        if not self.recording:
            return
        try:
            k = int(self.rca._PENDING_STEPS) - 1
            if k >= 0:
                m = self.rca._PENDING_IMPULSES[0][k]
            else:
                m = self.rca._CONTACT_VIEW[0].get_contact_force_matrix(dt=dt)
        except Exception:  # noqa: BLE001
            self.samples.append(None)
            self.n_contacts.append(0)
            return
        self._index()
        sub = m[self.rows][:, self.cols]
        self.samples.append(float(sub[..., 2].sum()))
        self.n_contacts.append(int((sub.norm(dim=-1) > 0).sum()))

    def take(self):
        """Samples since the last take() (None entries dropped)."""
        s = [x for x in self.samples if x is not None]
        self.samples, self.n_contacts = [], []
        return s

    def close(self):
        self.recording = False
        self.sub = None


def water_density(system):
    """kg/m^3 the backend assigns to the water. Newton: Model.particle_mass / (2r)^3 (checked == 1000 kg/m^3);
    PhysX: the OmniGibson fluid system's particle_density."""
    d = getattr(system, "particle_density", None)
    if d is not None:
        return float(d)
    return 1000.0


# ---------------------------------------------------------------- exit classification by location
class ExitZ:
    """Companion to _lib.liquid_motion.SpillTracker (same container region, same particle radius band). For every
    particle the tracker marks as exited for the first time, the exit is classified by WHERE its path left the
    container (inside or over the opening -> escaped; crossing interpolated between the two samples with
    _lib.particles.crossing_points), not by its history (SpillTracker.rimmed is sticky: water that was ever
    heaped above the interior top counts as poured even if it later leaves through the base; review F4 minor):
        spill   crossed out at or above the interior top (out of the region over the opening, i.e. over the lip;
                the same z test as ExitTracker / SpillTracker's over-rim class; was 'top minus one 2.5 mm z cell')
        bottom  crossed out below the interior floor of its column, within the footprint (into / through the base)
        walls   anything else (through a side wall)
    Positions are reference-frame positions (Container.to_ref). Records per-particle tags given by the caller."""

    NAMES = {1: "bottom", 2: "walls", 3: "spill"}

    def __init__(self, tracker):
        self.trk = tracker
        self.c = tracker.c
        self.band = tracker.rp
        self.cls = th.zeros(0, dtype=th.int8)
        self.exit_z = th.zeros(0)
        self.tags = {}
        self._seen = th.zeros(0, dtype=th.bool)
        self._last = None

    def update(self, p_ref, **tags):
        from _lib.particles import crossing_points

        p_ref = p_ref.float()
        n = p_ref.shape[0]
        if n > self.cls.shape[0]:
            g = n - self.cls.shape[0]
            self.cls = th.cat([self.cls, th.zeros(g, dtype=th.int8)])
            self.exit_z = th.cat([self.exit_z, th.full((g,), float("nan"))])
            self._seen = th.cat([self._seen, th.zeros(g, dtype=th.bool)])
            for k in self.tags:
                self.tags[k] = th.cat([self.tags[k], th.full((g,), float("nan"))])
            if self._last is not None:
                self._last = th.cat([self._last, th.full((g, 3), float("nan"))])
        for k in tags:
            if k not in self.tags:
                self.tags[k] = th.full((n,), float("nan"))
        c = self.c
        new = (self.trk.cls > 0) & ~self._seen
        if new.any():
            idx = th.nonzero(new).squeeze(1)
            cur = p_ref[idx]
            if self._last is not None:
                prev = self._last[idx]
                ok = th.isfinite(prev).all(dim=1)
                prev = th.where(ok.unsqueeze(1), prev, cur)
                cross = crossing_points(lambda q: c.region(q, self.band)[4], prev, cur)
            else:
                cross = cur
            rc = th.sqrt((cross[:, 0] - c.cx) ** 2 + (cross[:, 1] - c.cy) ** 2)
            zc = cross[:, 2]
            floor = c.floor_at(cross)
            cls = th.where(
                zc >= c.top_z,
                th.tensor(3, dtype=th.int8),
                th.where(
                    (zc < floor + 0.5 * c.GRID_Z) & (rc < c.R), th.tensor(1, dtype=th.int8), th.tensor(2, dtype=th.int8)
                ),
            )
            self.cls[idx] = cls
            self.exit_z[idx] = zc - floor
            for k, v in tags.items():
                self.tags[k][idx] = float(v)
            self._seen[idx] = True
        self._last = p_ref

    def counts(self):
        return {name: int((self.cls == k).sum()) for k, name in self.NAMES.items()}

    def mask(self, kind):
        k = {v: k for k, v in self.NAMES.items()}[kind]
        return self.cls == k


def theta_ref_deg(H, R, h):
    """tan(theta) = (H - h) / R, in degrees."""
    return math.degrees(math.atan2(H - h, R))
