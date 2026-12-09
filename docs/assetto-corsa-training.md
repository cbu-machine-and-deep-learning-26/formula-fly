# Training in Assetto Corsa (GH-29)

`scripts/train.py` trains in Assetto Corsa (the original 2014 AC, through AssettoCorsaGym)
with the same PPO loop and YAML conditions as the MuJoCo practice track. Two processes:

- `scripts/ac_env_server.py` runs next to AC on the Windows box, in AssettoCorsaGym's
  Python 3.9 env. It owns the car and answers reset and step requests on TCP 2351.
- The trainer builds `env.type: assetto_corsa`, an `AssettoCorsaTrack`
  (`fly_driver/envs/assetto_corsa.py`) that connects to the server. It has
  `PracticeTrack`'s `reset`/`step` and `info` keys and takes the same `reward` callable.

This is not the driving bridge in [assetto-corsa-bridge.md](assetto-corsa-bridge.md). The
bridge pushes frames and never waits. The env server waits for the trainer to ask.

## How it behaves

**Resets.** Upstream's reset (`AssettoCorsaEnv/ac_env.py` → `ac_client.py` → the
`sensors_par` plugin) closes the UDP link, sends `reset` to the plugin's management port,
which calls Custom Shaders Patch's `ac.ext_resetCar()`, sleeps 1 s, reconnects and flushes
three ticks. CSP documents that call as "resets car to the road invalidating lap": the car
goes back on the road **where it stopped**, at rest. CSP's Python API has no call that puts
the car at a chosen point, and upstream adds none. So:

- There are **no random starts.** Each episode starts where the last one ended, which
  spreads starts round the lap on its own, biased towards the corners the policy fails at.
- There is **no fixed start** for evaluation either. Evaluation uses the same env and
  starts wherever the car is. Lap times are still comparable, because a lap is timed from
  the first crossing of the line (the out lap), as on the practice track.
- `reset(seed=...)` accepts the seed and ignores it.

The server checks every reset: the car must come back with its centre on the track and all
four tyres in, or it resets again, up to three times. After that the trainer's connection
closes and its env raises. Each reset is logged with its duration and position.

**Gear after a reset.** `ac.ext_resetCar()` leaves the SF70H in neutral (AC gear 1; 2 is
first). The auto-shifter only engages first under enough throttle: 0.5 or more takes
0.5-1 s, 0.33 takes 5.6 s, and 0.15 never makes it inside the 8 s slow window. In
`flyvis_cx_ac_v6`, all 177 episodes started in neutral and 34 never left it. So after a
reset lands on the road, the server presses upstream's shift-up (vJoy button 0) for 0.1 s
with the pedals released, checks `actualGear`, and presses once more if the car is still
not in first. A car still out of gear is logged as a warning, not a failed reset. The log
counts gear-ups and failures: `in gear 2 after a reset (N gear-ups so far)` and `still in
gear 1 after two gear-ups (N gear-ups, M failures so far)`.

Getting chosen starts would need a CSP **Lua** app (`physics.setCarPosition`) next to the
plugin. That is new plugin code and not part of this task.

**Episode ends.** Upstream's own terminations are switched off on the server, and the env
decides:

| End | Kind | Rule |
|---|---|---|
| Off track | terminated | `tyres_out / 4 > track_limit`; the default 0.5 is upstream's "three tyres out" |
| Stall | terminated | slower than `stall_speed_mps` (1 m/s) for `stall_s` seconds; off unless set |
| Step cap | truncated | `env.max_steps` |
| Late trainer | truncated | one step missed more than `max_missed_ticks` (5) ticks |
| Interrupted | truncated | AC ended the session, or another client reset the car |

**Real time.** A step applies its control at once and blocks until AC's next tick (20 ms
at 50 Hz). AC does not wait. When the trainer comes back late, the server drains the stale
UDP states and answers with the newest tick, so the observation is never old. The skipped
ticks show as a gap in AC's tick counter: `info["missed_ticks"]` per step,
`env.missed_ticks` in total, and a warning per episode that missed any. While the trainer is
away the car drives on with its last control, so a gap of more than `max_missed_ticks` ends
the episode instead of crediting the policy with driving it did not do. **Every PPO update
is such a gap**, so each rollout boundary costs one episode and one reset.

**Black frames.** Upstream's capture reader strips trailing zero bytes, so an all-black frame
(a camera change or fade) came back empty and the reshape error ended the env server.
`AssettoCorsaCar` reads the capture whole instead (`CaptureReader` in
`fly_driver/bridge/assetto.py`). A read that still comes back short reuses the last frame and
logs `screen capture read ... reusing the last frame (N so far)`.

**Periodic evaluation** opens a second connection while the training one sits idle. The
server serves both under one lock. The evaluation's reset moves the car, so the training
env's next step comes back `truncated` with `info["interrupted"]`, and training resets.

**Track position** comes from AC and upstream's track data: `arclength_m` is
`NormalizedSplinePosition × TrackLength` (0 at the line), `lateral_m` is upstream's distance
to AC's racing line, `on_track` is the car centre inside upstream's occupancy grid, and
`off_track_fraction` is `tyres_out / 4`. There is no off-track time penalty; `lap_time`
equals `lap_time_raw`.

**Protocol** (`fly_driver/bridge/wire.py`). On connect the server sends a JSON hello:
`track`, `car`, `frame_shape`, `frame_rate_hz`. The env refuses a server whose hello differs
from its config. Then the trainer sends `!Bddd` (kind, steer, throttle, brake), with kind 1
for reset and 2 for step. The server answers `!I?IdddddB?` (episode count, ended, tick,
time, lap distance, track length, lateral, speed, tyres out, centre on track) followed by
the bridge's frame record. See `fly_driver/bridge/env_link.py`.

## The AC box: csds-pc-2

Inspected read-only on 2026-10-21 over SSH as `stoff`:

| Needed | State |
|---|---|
| Assetto Corsa | Installed, `C:\Program Files (x86)\Steam\steamapps\common\assettocorsa`, build 14923034 |
| Silverstone | `content\tracks\ks_silverstone`, with the `gp` layout |
| `dallara_f317` | **Not installed.** The Formula cars present are `ks_ferrari_sf70h`, `ks_ferrari_sf15t`, `tatuusfa1` |
| Custom Shaders Patch | **Missing** (no `extension\`, no `dwrite.dll`). Without it there is no reset at all |
| `sensors_par` plugin | **Missing** from `apps\python` |
| Socket DLLs in `system\x64` | **Missing** (only `python33.dll`, `Python33.zip`, `openvr_api.dll`) |
| vJoy | **Missing** (no `C:\Program Files\vJoy`, no device) |
| Python 3.9 / conda | **Missing.** Only Python 3.11 (`C:\Program Files\Python311`); no conda |
| AssettoCorsaGym checkout | **Missing** everywhere under `C:\Users` and `C:\` |
| Occupancy grid `ks_silverstone-gp_0.1m.pkl` | **Missing** (comes from HuggingFace `dasgringuen/assettoCorsaGym`) |
| AC video settings (`CSDS 2`'s profile) | 3440×1440 fullscreen, no FPS cap. Upstream needs 640×480 windowed at 50 FPS |
| AC controls (`CSDS 2`'s profile) | `INPUT_METHOD=KEYBOARD`. Needs vJoy |
| Inbound firewall for 2351 | None. Only needed for a trainer on another machine |
| GPU | RTX 4090 |
| Fly stack | `C:\Users\student\formula-fly` with `.venv-flyvis` and earlier runs |

**The car.** Upstream ships steering maps only for `dallara_f317`, `bmw_z4_gt3` and
`ks_mazda_miata`, and `AssettoCorsaEnv` reads `AssettoCorsaConfigs/cars/<car>/steer_map.csv`
at start-up. Either buy the DLC that contains `dallara_f317`, or use `ks_ferrari_sf70h`,
which is the car the MuJoCo practice track models and the car GH-25's fly driver is fitted
to. For the SF70H, add `AssettoCorsaConfigs/cars/ks_ferrari_sf70h/steer_map.csv` in the
same two-row form as the Dallara's (`action_steerAngle,steerAngle`, then
`-a,-lock` and `a,lock`). Measure `lock` (degrees of steering wheel at full lock) in game,
and take `a = lock / 449.3`, the ratio the Dallara's row implies (`0.534 = 240 / 449.3`).
Then pass `--car ks_ferrari_sf70h` to the server and `car: ks_ferrari_sf70h` in the YAML.

**Sessions.** The console session belongs to `CSDS 2`, whose profile is `C:\Users\griss`
(Documents redirected to OneDrive). AC must render in an interactive desktop, and the
server must run **in the same session as AC**: the plugin's screen capture hands frames
over through `Local\` named events and shared memory, which Windows scopes to one session.
An SSH shell is a different session, so the server cannot be started from SSH directly.

- Start AC at the console as `CSDS 2` (Steam → Assetto Corsa → Hotlap, SF70H or Dallara,
  Silverstone GP, `sensors_par` enabled).
- Start the server in that session with a scheduled task that runs only when `CSDS 2` is
  logged on (`/IT`). As an admin over SSH:

  ```powershell
  schtasks /Create /TN fly_ac_env_server /SC ONCE /ST 00:00 /RU "CSDS 2" /IT /F `
    /TR "cmd /c cd /d C:\Users\student\formula-fly && C:\path\to\p309\python.exe scripts\ac_env_server.py --gym-root C:\src\assetto_corsa_gym --car ks_ferrari_sf70h > ac_env_server.log 2>&1"
  schtasks /Run /TN fly_ac_env_server
  ```

  `schtasks` may ask for `CSDS 2`'s password even with `/IT`; if it does, create the same
  task in Task Scheduler with "Run only when user is logged on". Whoever is logged on at the
  console sees the server's window; that is expected.
- The trainer does not need the desktop. Run it over SSH as `student` against
  `127.0.0.1:2351`; loopback TCP crosses sessions.

## One-time setup on csds-pc-2

Do the AssettoCorsaGym install from [running-the-stacks.md](running-the-stacks.md#assettocorsagym-car)
and the plugin settings from [assetto-corsa-bridge.md](assetto-corsa-bridge.md#one-time-setup-on-the-windows-box),
which together cover every **Missing** row above: Content Manager and CSP, vJoy, the
`p309` conda env, the plugin and its `system\x64` libraries, the occupancy grid, 640×480
windowed at 50 FPS, and `sensors_par/config.py` with `ego_sampling_freq = 50`,
`screen_capture_enable = True`, `screen_capture_freq = 50`, 96×96 and `bgr`. Do it in
`CSDS 2`'s session, because AC's settings live in that user's Documents.

## Run it

1. AC in a Hotlap at the console, as above.
2. The env server, by the scheduled task. Its log should show `env server for
   ks_silverstone-gp/<car> on 127.0.0.1:2351`.
3. A condition YAML for the trainer (keep it outside `fly_driver/configs/` until a
   reviewed config lands there):

   ```yaml
   name: ac_flyvis_frozen
   seeds: [0]
   total_env_steps: 1000000
   eye: {type: flyvis, frozen: true}
   env:
     type: assetto_corsa
     max_steps: 15000
     params:
       host: 127.0.0.1
       port: 2351
       track: ks_silverstone-gp
       car: ks_ferrari_sf70h      # or dallara_f317 once installed
       stall_s: 5.0
       # track_limit: 0.5, terminate_off_track: true, max_missed_ticks: 5
   ppo: {rollout_steps: 4096, minibatches: 32, epochs: 10}
   eval: {every_updates: 0}
   ```

4. The trainer, over SSH as `student`. A process started in a Windows SSH session dies
   when the session closes, so for a real run launch it detached (a `schtasks` task as
   `student`, or `Win32_Process Create`) and log to a file:

   ```powershell
   cd C:\Users\student\formula-fly
   .venv-flyvis\Scripts\python.exe scripts\train.py --config ac_flyvis_frozen.yaml
   ```

**Split host** (trainer on a Spark or a Mac): start the server with `--host 0.0.0.0`, allow
inbound TCP 2351 on csds-pc-2, and set `host:` to the box's address. The env is identical.

**Dry run without AC**, anywhere: `python scripts/ac_env_server.py --fake`, then the same
YAML with `port: 2351`. The fake reports whatever `--track` and `--car` it is given.
Verified on a Mac: `--total-env-steps 4096` with the pixel eye, 1024-step rollouts and an
evaluation every two updates completed in 114 s, with 20 training episodes, 23 resets and
both evaluations interrupting the training episode as designed. The fake also runs under
Python 3.9.

## What to check on the box

1. **Where a reset lands.** The server logs `reset N took S s: at D m, T tyres out`. Drive
   off at a known point and confirm the car comes back on the road near `D`, at rest, facing
   forwards. If it lands somewhere else (the pits, the grid), the "no fixed start" note above
   is wrong and the doc needs correcting.
2. **Reset time.** Upstream sleeps 1 s and flushes three ticks, so expect 1.1 to 1.5 s.
   Retries (`reset 2`, `reset 3`) mean the car came back off the road.
3. **Tick rate.** At 50 FPS with capture on, `info["missed_ticks"]` must be 0 on almost
   every step outside PPO updates. A steady trickle of single misses means AC is not
   holding 50 Hz or the trainer's step (eye + policy) is too slow; time it.
4. **Steer sign and scale**, as in the bridge doc: `steer=+0.5` must turn right, and full
   lock must match the car's wheel.
5. **Frames.** The first frame of each episode should be the cockpit view at 96×96 RGB.
6. **Off-track rule.** Put two, then three tyres on the grass; the episode must end at three.

## Throughput

Real time bounds everything: 50 steps/s, so **1M steps take 5.6 h** of driving. On top of
that, per episode, one reset of about 1.1 to 1.5 s, and per PPO update, the update itself
plus the episode it truncates. With 4096-step rollouts, 1M steps is 244 updates; at, say,
10 s per update on the 4090 and 1.5 s per reset, that adds about 45 min plus the resets of
ordinary episode ends. Seeds and conditions cannot run in parallel on one AC. Expect about
one condition-seed per working day.

On the Mac the fake's ticks slip by tens of milliseconds because `time.sleep` overshoots
there by about 44 ms, so the fake reports missed ticks that real AC would not. That is the
counter working, not the protocol.

## Coached training from the 5090 lap teacher

The first MuJoCo driver that finishes laps (`runs/lap_teacher_20261106` on the CBU lab 5090s:
60-70% of drives a lap, 2:38-2:43) moves to AC with the strategy it was trained with there:
`scripts/coach_loop.py`, wall-clock segments that each warm-start from the best checkpoint so
far, with Claude reviewing the reward between segments
([reward-coach.md](reward-coach.md)). The condition is
`fly_driver/configs/train_flyvis_cx_ac_lap.yaml`: v6's AC env, the lap teacher's reward, PPO
settings and driving teacher, `init_from` its best.

**The driving teacher on AC.** The env server sends the car's position and yaw, and
`borders_csv` (AssettoCorsaGym's track CSV) gives the centreline midway between the edges. The
teacher reads its arclength, lateral offset and heading error from those, never AC's
`LapDist`: that runs along AC's racing line, 5,804 m against the centreline's 5,880 m. The CSV's axes are
right-handed and AC's yaw is the heading in them (0.1 degrees off over 4,269 moving samples).
`scripts/teacher_lap.py --config <AC config>` has the teacher drive AC alone: run it before
training. The teacher trains in the vectorized loop, which runs AC's one env in process. Run
the env server from the same checkout as the trainer: the trainer refuses a server whose
telemetry fields differ.

**Starts.** AC's own calls cannot place the car, so `relocate` has the teacher drive a random distance
before each training episode, and a second reset leaves the car at rest there. Without it (Nov
30, 2026), the warm-started policy crashed 25-30 m after each reset, and nearly all of 206 drives over six
updates were at one corner. Evaluations do not relocate.

**Focused starts.** CSP can: `scripts/ac_view_app` lets Lua apps move the car
(`physics.setCarPosition`; its state line says `physics=true`). With `start_focus` and
`move_file`, the env writes a place on the centreline to `logs\move.txt`, the app puts the car
there, and the reset stops it. A move that does not arrive in 2 s falls back to `relocate`.
Zones are centreline metres, like the practice track's; AC's lap distance is about 65 m less near
Vale, and the reset leaves the car on AC's racing line about 30 m before the point asked for.
The reason was Vale: over `ac_view` segments 0 and 1 (Dec 1, 2026), 1 of 61 drives that reached
it got through, against 53% at Village and 44% at Copse, and every crash there was at
5,344-5,360 m of AC's lap. A reset after a crash moved the car past the corner, so the next try
came a lap of driving later. Moving the car there by the teacher instead would cost up to a lap
of driving per start. As on the practice track, only uniform starts are scored.

What does not carry over: the corner bonus needs corner events, which the AC env has not. The
coach's guardrails refuse it for an `assetto_corsa` recipe, and the teacher's knobs too, so a
review cannot turn the teacher on without `borders_csv`.

```powershell
python scripts\coach_loop.py --config fly_driver\configs\train_flyvis_cx_ac_lap.yaml `
  --prefix ac_lap --hours 48 --first-segment-hours 4 --segment-hours 4 `
  --num-envs 1 --steps-per-env 16384
```

- **One env, long rollouts.** Every PPO update ends the AC episode it interrupts, so the
  rollout caps a drive. 8192 steps (2.7 min) covered only 5.0-5.6 km at the fly's 110-135 km/h
  (Dec 2, 2026), short of a lap, so 16384 (5.5 min). The config's `start_on_crossing: false`
  counts a lap after one track length from wherever the drive starts.
- **4 h segments.** A segment is only scored, and reviewed, once it has 50 uniform-start drives
  (half the drives start focused); longer drives need more than 3 h for that.
- **Seed `runs/ac_lap/best/` first** with the lap teacher's `policy_best.pt` and
  `brain_best.pt` and a `best.json` whose `score` is 0. With the MuJoCo score (9,955 m), no AC
  window would ever beat it, and every segment would restart from the MuJoCo brain.

### Back to AC's own picture, in stages

The fly learned on the plain view; AC's own picture comes back a stage at a time, each once the
fly laps in the last. A new stage gets a new prefix whose `best/` is the last stage's with
`score` 0, so its first window is kept even if it scores less than the old view did.

1. **Trees and buildings** (`ac_trees`, Dec 2, 2026). `logs/plain_parts.txt` on the AC PC holds
   `scenery hide:curb hide:groove hide:refl hide:shadow hide:tile hide:stone hide:barrier
   hide:fence hide:tyres hide:wall hide:serraglio hide:metal`: `scripts/ac_view_app` shows AC's
   scenery again but keeps its kerbs, road marks and trackside barriers hidden. The config's
   `ac_sky` fades AC's sky, and what stands against it, in over MuJoCo's plain sky, and
   `lab\start.ps1` sets AC's weather to `3_clear` so that sky is plain too. Shown whole, the
   scenery stopped the fly within metres (it brakes for the stands moving past above the
   horizon, where MuJoCo's sky is empty); at 0.25 it stalled within ~200 m; at 0 in the same
   weather it drove as before. It starts at 0.1 and goes up as the fly copes. The scenery it
   shows casts no shadow, as in MuJoCo. The app lists every material it can hide in
   `logs/hidden_materials.txt`.
2. Clouds (the team's `4_mid_clear`), then the barriers and fences.
3. AC's grass and kerbs.
4. AC's road: the checker fades over several steps. Without it the fly stops braking.

`scripts/evaluate.py --checkpoint` drives a checkpoint in AC when the `config.yaml` beside it
is an AC condition: the baseline, the 5090 brain with no AC training, runs that way first.
On csds-pc-2 the whole job (AC, env server, frame check, baseline, coach loop and a watchdog
that restarts AC and the server) starts from `C:\Users\student\formula-fly-ac-lap\lab\start.ps1`
once `student` is signed in at the PC; `lab\stop.ps1` stops it.

## Matching AC to MuJoCo

`env.params.match_mujoco: true` makes AC look and respond more like the practice track's car
(`fly_driver/envs/mujoco_match.py`). All numbers are from Nov 30 and Dec 1, 2026, on csds-pc-2.

**Camera.** `scripts/ac_view_app` (a CSP Lua app; copy it to `<AC>\apps\lua\fly_view`) moves AC's
cockpit camera to the MuJoCo head camera's place: 1.85 m behind the front axle, 75 degrees, and
level with the **ground** (AC's SF70H sits 1.0 degrees nose up on it). It is 0.926 m above the
drawn track while driving, as MuJoCo's is, which is 1.016 m above AC's own road when parked (the
track below is drawn 8 cm up, and the car sinks about 1 cm). It is corrected at rest, never saved,
and AC's car model is hidden. It acts only while `logs\mujoco_view.on` exists, and
`logs\view_state.txt` shows where the camera is. Do not use `ac.grabCamera`: that camera trails
metres behind the car at speed, which a parked check does not show. AC also moves the cockpit
camera with g-forces and bumps (`camera_manager.ini` `[SHAKE]`, 1.4 on this PC, up to 24 cm);
MuJoCo's never moves, so `lab\start.ps1` sets those to 0 (AC must be closed: it rewrites the
file when it exits). `max_drift` then stays at 0.000 over a lap.

**Track.** While `logs\plain_track.on` exists, the same app draws MuJoCo's track on AC's own
ground and hides AC's scenery and kerbs: a 1 m kerb along both edges, up to 100 m of grass beyond
it, and MuJoCo's road checker (4 m cells, each half of the road out of step). The strips come from
the teacher's border file (`fly_driver/envs/track_edges.py`; they never cover road):
`python scripts\ac_view_edges.py <borders csv> logs\track_edges.csv`. AC's physics, track shape
and grip are unchanged, no game file changes, and it goes when the flag does or the app reloads.
**Say so wherever results or footage from it are shown.** `lab\start.ps1` refuses to train
unless it is drawn. Why each part is needed:

- Silverstone's run-off is the same asphalt as its road (one material), so the edge was often
  missing from the picture, and buildings read as kerbs.
- The checker is how the fly judges its speed. Without it, it braked on 2.6% of steps where the
  teacher braked on 26.4%. Fading MuJoCo's own checker to 25% did the same there: braking when
  too fast fell from 0.21 to 0.01, while steering hardly changed.

**Capture.** AssettoCorsaGym's capture shrinks 640x480 to 96x96 with `cv2.INTER_LINEAR`, which
samples a few pixels instead of averaging: thin kerbs became dashes and the far road flickered.
`lab\start.ps1` swaps `INTER_AREA` into `apps\python\sensors_par\screen_capture.py` while AC is
closed (kept as `.before-fly`, put back by `lab\stop.ps1 -AC`).

**Image.** The env takes the middle square of the squeezed frame (no sidebar) and adds the MuJoCo
sky, and the MuJoCo car's nose and front wheels at the angle MuJoCo's wheels would have now
(`scripts/ac_match_car.py` renders 41 angles; the fly sees its own steering in MuJoCo). Each ground
pixel is a mix of the drawn kerb, grass and road checker, unmixed by colour into MuJoCo's colours,
and the far checker is faded row by row as MuJoCo's texture filtering fades it.

**The 5090 brain, driving AC from the same 12 starts with no training**, as each change was added
(Dec 1, 2026; drives capped at 1,000 m in the first two rows, 6,000 m after):

| View | Mean | Median | Longest | Ends |
|---|---|---|---|---|
| AC's own track, one colour a pixel | 231 m | 226 m | 525 m | 11 crashes, 1 stall |
| + kerb, grass, no scenery | 627 m | 625 m | cap | 4 caps, 8 crashes |
| + whole-kerb colour, camera level with the ground | 670 m | 658 m | 1,463 m | 11 crashes, 1 stall |
| + road checker | 1,844 m | 1,486 m | 4,161 m | 9 crashes, 3 stalls |
| + no shake, area capture, far fade, camera height, turning wheels | 1,800 m | 1,489 m | 4,159 m | 12 crashes |

With the checker it drove about 70 km/h on average and stalled at a hairpin; with everything it
reached 135-170 km/h and crashed only at two corners (about 792 m and 5,345 m of AC's lap). Two
drives of runs stopped early, in between, went 5,617 and 5,619 m of the 5,804 m lap. Steering
direction changes above 100 km/h fell from 1.0/s (43 s) to 0.3/s (566 s). The fly still drives
on AC's camera alone.

Open-loop scores on recorded teacher laps (steering correlation, right way) are misleading for
this: in MuJoCo the turning wheels show the teacher's steering, and the AC laps without them
scored lower whatever else changed. Judge changes by driving.

**Pedals.** At 49 km/h, 50% throttle gives 11.4 m/s2 in MuJoCo and 1.2 in AC, and `controls.ini` has
brake `GAMMA=2.4`. `scripts/ac_calibrate.py sweep` measured AC; the env sends the AC pedal whose
acceleration is nearest MuJoCo's at that speed. Below about 60 km/h AC's most is about half of
MuJoCo's. There are few samples above 126 km/h, where the last row is held. The scripts that fitted
`data/ac_mujoco_match.npz` from the sweep and the MuJoCo renders are not in the repo.

**Steering.** With jitter on the command (18.3 direction changes a second), MuJoCo's wheels made
6.5; AC's follow the command on the same tick. A four-tap filter fitted to MuJoCo's wheels makes
8.6, for about 11 ms of delay. AC's image may already be about 50 ms late (a rough estimate), so
keep the filter short. A speed-dependent scale (0.81-0.95) makes the car turn as much as MuJoCo's.
MuJoCo's wheels also stick before their first large move, then follow small commands. That is
not copied.

**Assists.** MuJoCo has traction control and ABS. `lab\start.ps1` sets AC's to `TRACTION_CONTROL=2`
and `ABS=2` (`1` gave the SF70H no traction control) and keeps the old file as
`assists.ini.before-fly`; `lab\stop.ps1 -AC` puts it back.

**Daylight.** AC's clock runs in real time (`TIME_MULT=1` in `race.ini`). The `ac_match` run started
at about 13:25 in the game, and 6.3 hours later the game was pitch black (mean pixel 2.6 of 255,
against 139 at the start). The teacher uses position, so it kept lapping while the fly drove blind.
From the same checkpoint, the fly's first update averaged 122 m at about 16:25 in the game and 44 m
at about 19:25. The matched view hid the dark: it draws its own sky and car, and the unlit ground
comes out as plain road with no edges, as bright on average as by day. Check AC's own frame.
`lab\start.ps1` now holds the clock at 10:48 (`SUN_ANGLE=-35`, `TIME_MULT=0`), about when the
matched view was measured. It keeps the old file as `race.ini.before-fly`, which `lab\stop.ps1 -AC`
puts back, and refuses to train unless `view_state.txt` ends with `time=10:4x mult=0`.

**Driving, before any AC training.** The same brain drove each set-up from the same 12 starts, capped
at 420 m. Mean distances were 218 m (AC's steering and pedals), 196 m (matched steering and pedals)
and 161 m (matched steering, AC's pedals). Every paired 95% interval included zero, so no set-up
clearly went farther. Matched steering and pedals had no stalls in 12 drives (3 and 4 for the
others), reached 190 km/h, and made 1.0 steering direction change a second above 100 km/h. Compare
set-ups only from the same starts: from different starts, AC's own controls averaged 319 m
(near-identical ground paint), then 61 m.

## Filming the fly's laps

The fly drives a simplified view, so its laps are filmed from AC's replay in AC's own graphics
(docs/paper/main.tex, "Filming the fly's laps").

1. Stop training. `scripts/ac_film_lap.py <policy> <start m> ...` drives the checkpoint (actions
   sampled as in training: the mean action crashed within 40 s twice) until a lap, and saves
   `logs/film/lap.npz` and `lap.json`.
2. Close AC with the `fly_ac_stop` task. AC writes the session's replay to
   `Documents\Assetto Corsa\replay\temp\`; copy it into `replay\` under a new name. AC keeps about
   47 minutes of driving (`cfg\replay.ini` MAX_SIZE_MB=26), so do this soon after the lap.
3. For 1080p, back up `cfg\video.ini` and `cfg\race.ini`, set WIDTH=1920 HEIGHT=1080 and, in
   race.ini's `[REPLAY]`, `FILENAME=<name>.acreplay` and `ACTIVE=1`, remove `logs\mujoco_view.on`
   and `logs\plain_track.on`, and start AC (task `fly_ac_lap_start`).
4. Drive the replay through `logs\replay.txt`, one command per new id: `<id> scan` writes
   `logs\replay_scan.csv`; `scripts/ac_find_replay_lap.py` finds the lap's frame; `<id> play <frame>`
   plays from there in real time; `<id> cam <ac.CameraMode>` and `<id> drivable <n>` change camera.
   Record AC's client area with ffmpeg gdigrab. The replay keeps the car hidden and inactive, as
   it was while the fly drove; the app shows it again on each replayed frame. `<id> stop` ends the
   play and writes `logs\replay_play.csv`: every update's seconds since `play`, replay frame, rpm,
   gear, gas, brake, speed, camera mode, spline position, and the camera's and the car's world
   position, for the film's engine sound.
5. Put video.ini and race.ini back and run `lab\start.ps1`. Its view check needs the app's state
   line to end with `move_error=...`, so keep new fields before `plain=`.

**The fly in the seat.** A replay has no live brain, so the fly driver ([fly-driver.md](fly-driver.md))
would sit at rest. Before filming, `python scripts/cockpit/replay_pose_track.py <policy>` runs the
checkpoint's eye and brain over the lap's frames again, on the CPU (about 5 minutes), and writes
`logs\film\replay_pose.csv`: each step's pose, as the live stream would have sent it, with the
spline position it shows from. The Fly Pose app reads the file when a replay starts and shows the
pose for where the replayed car is; a car slower than 1 km/h is standing and the fly rests. It goes
by place because counted frames drift: against the Dec 3 replay scan, place put the pose within
25 ms on 95% of samples (98 ms at worst), and counting frames at 33.37 a second was 0.1 to 0.3 s out.
The lap's frames are every 2nd step, so each is shown to the eye twice: the eye and brain then take
as many 1/50 s steps as they did live. The re-run's steer follows the recorded one (r = 0.80, the
drive having sampled its actions) and fits best with no shift. Past the end of the lap the place is
the lap's start again, so the fly repeats what it did there.

Cameras on the fly, also through `logs\replay.txt`:

| Command | Camera |
|---|---|
| `carcam N` | the car's Nth F6 camera (`ac.CameraMode.Car`), which AC fixes to the car, so it does not fall behind at speed |
| `flycam x,y,z` or `x,y,z,fov` | F6 camera 0 moved to look at the fly's head from x m to its side, y m above and z m ahead of it; in memory only |
| `orbit S` | once round the fly's head in S seconds, 2.5 m off: a grabbed camera, for the paused start |
| `pushin S` | from 7 m to 1.5 m ahead of the fly's head in S seconds, the same way |

`cam N` and `off` release a shot. While filming, the state line has `car_camera=<n> of <count>
head=<true or false> played=<rows>` before `plain=`. `head` is whether the fly's head, the object
cars hide in the cockpit camera, is active: compare `cam 0` with `carcam N`.

Gotchas: AC's own seek leaves playback paused once the scan has reached the end, hence `play`.
AC's instant-replay rewind counts 30 frames a second but records about 33.4, and records nothing
while a replay plays. In PowerShell, write the command with `Set-Content -NoNewline -Path ...
-Value ...`; the positional form silently wrote nothing.

## Cloning the teacher

Dec 1, 2026, on csds-pc-2: the 5090 lap-teacher brain copied the driving teacher's AC laps. **It
drove less far than the brain it started from, so it is not a warm start.**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File lab\start.ps1 -NoTrain   # AC, view and server, no job
python scripts\bc_record_teacher.py data\teacher_laps --laps 10
python scripts\bc_train.py --config fly_driver\configs\bc_flyvis_cx_ac_teacher.yaml
python scripts\ac_compare.py base=weights\lap_teacher_20261106\policy_best.pt `
    clone=runs\bc_ac_teacher\policy_final.pt --out logs\compare_clone.json
```

**Data.** Ten laps at 0.75 (83,564 frames, 62 launches, no crashes), with random steering pushes.
The label is always the teacher's command. Half the laps stop and start again every 300-900 m, and
the last lap is held out. Lag ended eight segments early, seven of them in one burst.

**Training.** Refitting the normaliser put the untrained brain's held-out loss at 0.514, against
0.171 with its own statistics, so this config keeps them. Epoch 29 of 30 was best, at 0.039.

**Driving**, once each from the same 12 starts, capped at 1,000 m (starts matched within 3 m on 10,
and 8 and 11 m apart on the others):

| Driver | Mean | Median | Ends | Direction changes above 100 km/h |
|---|---|---|---|---|
| 5090 brain | 231 m | 226 m | 11 crashes, 1 stall | 1.0/s over 43 s |
| Clone | 144 m | 64 m | 12 crashes | 0.4/s over 31 s |

The clone went 87 m less a start (95% interval 8 to 181 m less). Seven of its drives crashed within
75 m.

**The held-out loss misled.** On the held-out lap, more than 10 s after a start, the clone's steering
gain was 0.44 of the teacher's (5090 brain: 0.87) and it turned the right way on 84% of turning
frames (94%). At 4-10 s the gain was 0.26 against 0.62. Its loss fell because its throttle and its
average steering error improved, and squared error rewards small steering when the image is
ambiguous. In the first second the teacher is past half lock on 95% of frames, so those labels
weigh heavily. From 1 to 4 s the clone copies its nearly full throttle (the 5090 brain uses about
a third at 2-4 s). These fit the early crashes but do not prove their cause. Compare steering gain
and direction before trusting a loss.

**Repeated frames.** 24% of AC's frames repeat the one before (MuJoCo: none). Each plugin tick
signals a separate capture process and sends the telemetry at once, so the env can read the
previous image (the likely cause; not measured). On a MuJoCo lap, adding repeats
like that, or delaying every frame by 1-3 steps, moved the 5090 brain's open-loop steering
correlation only from 0.86 to 0.85; on a recorded AC lap it is 0.51 (0.51 on an earlier lap without
pushes too). So neither explains that gap. These tests are open-loop: a late image can still hurt a
live drive.

## Behaviour cloning on human laps

Pure online RL here is bounded by the wall clock, and the MuJoCo-trained driver does not
steer on AC's frames. So the AC driver starts from a clone: the round-6 MuJoCo checkpoint
(frozen flyvis eye, 4,096-neuron central complex, MLP head), fine-tuned by behaviour
cloning on our own human laps, then handed to PPO here through `init_from`.

**Why our own laps.** AssettoCorsaGym's human dataset (HuggingFace `dasgringuen/assettoCorsaGym`)
has no Silverstone laps, no SF70H, and no images: 183 telemetry channels at 25 Hz from the
Dallara F317, BMW Z4 GT3 and Miata at Barcelona, Red Bull Ring, Monza and Indianapolis.
Our policy sees only 96×96 nose-camera frames, so we drive the SF70H at Silverstone GP
ourselves and render the frames from the replay.

### From a drive to a dataset

1. **Drive** (below), and save the replay.
2. **Re-render the replay** on an AC box that is not training, in the desktop session AC
   runs in (csds-pc-2's `student` console for the first drive). Copy `scripts/bc_replay_app/`
   to `<AC>\apps\lua\fly_bc_replay\` once, copy the replay to
   `Documents\Assetto Corsa\replay\`, set `race.ini`'s `[REPLAY] ACTIVE=1` and
   `FILENAME=<replay file name>` (back it up first), turn smoke off, and start AC as for
   training (`fly_ac_start`: 640×480 windowed, 50 FPS, nose camera). For smoke, put
   `[SMOKE]` / `ENABLED=0` in `Documents\Assetto Corsa\cfg\extension\particles_fx.ini`
   (CSP's Particles FX) and set `video.ini`'s `SMOKE=0`. Smoke must be off because AC
   renders each held step several times, and CSP's long-lasting tyre smoke builds up on
   every one, until the replay is in a haze that Ryan's own screen recording of the drive
   never shows. `video.ini` alone does not stop it. The only frames that lose real smoke are
   lock-ups and spins. Keep the console untouched while it renders: the capture is a grab of
   the screen where AC's window is, and it waits whenever another window covers AC. The Lua app keeps the camera on
   the F1 nose view (`DRIVABLE_MODE=4`), hides all of AC's UI in the replay (its playback
   bar would sit in every frame), and holds the replay wherever
   `scripts/bc_replay_capture.py` asks, so every frame is one 20 ms step of replay time
   whatever the frame rate. The grab is `sensors_par`'s own, so the frames are what the env
   server sends. Run it in AC's session (pc-2's `fly_ac_job`), in AssettoCorsaGym's env:

   ```powershell
   python scripts\bc_replay_capture.py --out C:\formula-fly-ac\bc\capture_<drive>
   ```

   It runs at about 9 frames/s, so a 4-minute drive takes 20 minutes. Afterwards stop AC
   (`fly_ac_stop`), restore `race.ini` and `video.ini` and delete the `particles_fx.ini`
   override, or AC opens the replay again and training runs without smoke.
3. **Pair frames with inputs**, anywhere with the repo:

   ```bash
   python scripts/bc_build_dataset.py --replay <drive>.acreplay --capture <drive>/capture \
       --out data/human_laps/<drive>.npz --strip <drive>_strip.png
   ```

   Three corrections make the frames match training's:
   - **Timing.** AC draws a held replay instant 20 ms ahead of the one asked for. The
     builder fits that shift from the car's pose (`fit_render_offset`: AC's reference point
     sits a fixed 0.58 m from the replay's, so on time the gap is constant in size) and
     reads the inputs at the instant actually drawn. Every frame must report the replay
     frame it asked for, and above 30 m/s (where the pose resolves time) a frame whose gap
     strays from the median by more than 10 ms of travel, half a step, is refused. On the first drive
     AC's frame index matched on all 11,468 frames, the fitted shift was +19 ms, and the
     worst frame was 6.7 ms off: AC blends between replay frames a little differently from
     linear interpolation, most visibly at 300 km/h.
   - **Sidebar.** Training frames carry AC's collapsed app sidebar down the right edge
     (columns 89-95 at 96×96, the scene at 0.117 × its brightness, a red marker at the
     bottom); the replay shows no UI, so `add_ac_sidebar` draws it, as measured on a
     training capture.
   - **Parked frames** (under 1 m/s with no throttle) are dropped; a launch is kept.
     Segments split at laps and gaps.

   The strip shows the hardest corners with their controls, half a second before and at the
   steering peak: check the sign by eye.

**Inputs.** `fly_driver/training/bc_data.py` reads the replay directly (version 16, the
player car): steering-wheel angle, gas and brake pedals, gear, pose, lap. On the first
drive they agreed with AC's own telemetry export (`telemetry_dump.act`, 20 Hz) to a steer
MAE of 0.47° (correlation 0.9997), throttle 1.6% and brake 0.8%, at a 10 ms lag. Steer is
the wheel angle over the SF70H's 180° lock, the env's `steer = ±1` (its `steer_map.csv`
maps ±0.4006 vJoy to ±180°); throttle and brake are the pedals, in [0, 1]. A 30 ms replay
frame is interpolated linearly to the 20 ms steps.

### Train

```bash
python scripts/bc_train.py --config fly_driver/configs/bc_flyvis_cx_ac.yaml
```

`fly_driver/training/bc.py`'s docstring has the details. The frozen eye runs once per drive
and its features are cached beside the `.npz`. The brain and the actor load from
`init_from` (round 6's best, `weights/round6_best/policy_update_00070.pt`). They learn the
human's actions by squared error of the clipped action. That error counts nothing the
env's clip would absorb anyway, so brake at -0.6 for a target of 0 is free. The brain gets
PPO's one-step gradient from membranes recomputed each epoch, in segment order. `log_std`
and the critic stay as the base checkpoint had them: human laps carry no rewards, and PPO
should start with its usual exploration. The policy's feature normaliser is refitted to the
brain's outputs on these laps. The last `holdout_laps` laps pick the epoch; the run writes
`policy_final.pt` and `brain_final.pt` for that epoch, `config.yaml` (the AC base config)
and `bc_log.csv` with the per-action error on both splits. Point a PPO config's
`init_from` at `runs/bc_flyvis_cx_ac/policy_final.pt`.

### First drive (2026-10-22)

Ryan's first drive: one valid lap (2:35.96 by AC's clock, including the pit start) and 73 s
of a second, re-rendered on csds-pc-2 in 19 minutes with CSP smoke off. After dropping the
parked start, 10,295 frames: 6,626 from lap 0 (training) and 3,669 from lap 1 (held out).
All 11,468 rendered frames reported the replay frame they asked for; above 30 m/s the worst
was 7 ms off. No frame was covered by another window (the largest frame-to-frame change is
an overhead bridge). Positive steer turns right: over lap 0 the heading turns -361°
(clockwise) and steer correlates -0.87 with that sign's yaw rate.

BC on it, held-out mean absolute error of the clipped action (steer, throttle, brake). The
held-out lap also picks the epoch, so these flatter BC slightly:

| | Steer | Throttle | Brake |
|---|---|---|---|
| Round-6 checkpoint, no BC | 0.854 | 0.464 | 0.162 |
| BC, brain and actor, 30 epochs (the config) | 0.338 | 0.376 | 0.134 |
| BC, brain and actor, best of 100 epochs (62) | 0.312 | 0.384 | 0.138 |
| BC, actor only, 30 epochs | 0.427 | 0.413 | 0.162 |
| A constant: the training lap's median action | 0.154 | 0.383 | 0.121 |

BC removes most of the base checkpoint's steering error, but one lap is not enough. On the
held-out lap the clone's steer correlates 0.15 with Ryan's (0.61 on the training lap) and
leans left by 0.17; without that bias its error is still 0.26, worse than a constant.
Throttle and brake only match the constant. Don't use this checkpoint as an `init_from`.
Train again with 10 or more laps; the target is 20 clean laps plus 5 recovery laps.

### Evening sessions (2026-10-22)

Three more sessions from Ryan, recorded at replay quality 4 (15 ms frames) and rendered on
csds-pc-2 in 70 minutes: 35,000 frames, of which 29,005 are kept once parked frames are
dropped. Session 3 holds three timed laps (118.32 s, 118.35 s, 110.52 s); sessions 1 and 2
hold out-laps only. All three render cleanly: at 15 ms, AC reports one replay frame more
than it was asked for, on every frame, and draws each 23-24 ms ahead; above 30 m/s no
frame is more than 5 ms off. The afternoon drive is held out whole, so no held-out frame
shares a session with a training frame.

Held-out MAE of the clipped action, against the evening sessions' median action (straight
ahead, full throttle):

| | Steer | Throttle | Brake |
|---|---|---|---|
| Round-6 checkpoint, no BC (both afternoon laps) | 0.888 | 0.505 | 0.173 |
| BC, 30 epochs, best (28), both afternoon laps | 0.177 | 0.372 | 0.174 |
| Constant, both afternoon laps | 0.122 | 0.348 | 0.112 |
| BC, the afternoon's clean lap only | 0.131 | 0.355 | 0.178 |
| Constant, the clean lap only | 0.105 | 0.328 | 0.106 |

Four times the data takes the held-out steer error from 0.34 to 0.18 and the clone's steer
correlation on the clean held-out lap from 0.15 to 0.53, with no left lean (+0.02). It
still does not beat the constant on steer, throttle or brake: on Silverstone a constant
straight-ahead, full-throttle action is right most of the time, and the clone's errors in
between cost more than they win in the corners. On the training laps it only matches the
constant (steer MAE 0.13-0.15, correlation 0.68-0.73), so it is underfitting, not only
failing to generalise. Not ready as an `init_from`; no closed-loop check was run.

### Recording laps

At the console of an AC box that is not training, with a wheel or a gamepad:

- **Content Manager or AC's launcher → Hotlap**, car **Ferrari SF70H**
  (`ks_ferrari_sf70h`), track **Silverstone, GP layout**. Weather `4_mid_clear` and the
  default time of day, as in training: the frames must look like the ones the fly sees.
- **Assists:** automatic gearbox and clutch (the env auto-shifts; gear is not an action).
  Ideal line off. Any steering, throttle and brake aids off.
- **Drive.** A Hotlap starts in the pits at rest. Drive at a pace you can repeat. After
  the clean laps, drive a few **recovery laps**: on each straight, let the car drift to
  two wheels on the kerb and steer back to the middle, and once a lap stop on the track
  and launch again. The fly's own failures look like this (resets in AC leave the car at
  rest where it stopped), and clean laps never show them. Keep three tyres inside: three
  out ends an env episode.
- **Save each replay before leaving the session.** AC keeps only one temporary replay and
  overwrites it in the next session: open Replay, then Save, after every session of a few
  laps. Copy each `.acreplay` from `Documents\Assetto Corsa\replay\` to
  `D:\formula-fly-ac\human_laps\<date>_<driver>\`, then re-render it as above.
