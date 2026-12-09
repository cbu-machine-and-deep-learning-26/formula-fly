-- GH-29: AC seen from the MuJoCo car's head camera, so a MuJoCo-trained fly sees what it learned
-- on. Copy this folder to <AC>\apps\lua\fly_view. It changes AC's cockpit camera only while FLAG
-- exists, never saves the change, and puts the old view back, so AC is unchanged for everyone
-- else on this PC.
--
-- It moves AC's own cockpit camera, which is fixed to the car. A camera held by a script
-- (ac.grabCamera) is placed a frame or more late: parked it looked right, but at speed it fell
-- metres behind the car and the engine cover and rear wing filled the fly's view (Nov 30, 2026).
--
-- It also hides the car's model (not its physics): the SF70H's cockpit covers the near road the
-- MuJoCo camera sees. The env draws the MuJoCo car's wheels and nose over the frame instead.
local LOGS = 'C:/Users/student/formula-fly-ac-lap/logs/'
local FLAG, STATE = LOGS .. 'mujoco_view.on', LOGS .. 'view_state.txt'

-- fly_driver/envs/car.py: CarConfig's camera is level and 0.926 m above the road while it drives
-- (0.955 m parked). AC's car sinks about 0.01 m, and the plain track is drawn LIFT (0.08 m) above
-- AC's road, so this is 0.926 + 0.01 + 0.08 m above AC's own road, parked. It is 1.85 m behind
-- the front axle (wheelbase 3.58 m, 45.5% of the weight on the front, camera 0.10 m ahead of the
-- centre of mass). Vertical field of view 75 degrees.
local HEIGHT, BEHIND_FRONT_AXLE, FOV = 1.016, 1.85, 75
-- Corrections at rest, SETTLE frames apart so each is on screen before the next is measured.
local CORRECTIONS, SETTLE = 12, 15
local PITCH_PER_DEGREE = 1

local active, saved, params, target, model = false, nil, nil, nil, nil
local corrections, frames, untilCheck, untilState, drift = 0, 0, 0, 0, 0

local function degrees(sine) return math.deg(math.asin(math.max(-1, math.min(1, sine)))) end

-- The camera's place and pitch in the car's own axes, measured from the ground under the wheels
-- at rest. The ground, not the body: AC's SF70H sits 1.0 degrees nose up on it, parked and
-- moving, so a camera level with the body looked a pixel too high, 3 cm too low.
local function measure(car)
  local wheels = car.wheels
  local front = (wheels[0].contactPoint + wheels[1].contactPoint) / 2
  local rear = (wheels[2].contactPoint + wheels[3].contactPoint) / 2
  local along = (front - rear):normalize()
  local up = along:clone():cross(car.side):normalize()
  if up:dot(car.up) < 0 then up = up * -1 end
  local at = front - along * BEHIND_FRONT_AXLE + up * HEIGHT - car.position
  return { forward = at:dot(car.look), up = at:dot(car.up), pitch = -degrees(car.look:dot(up)) }
end

-- Where the camera is now in the car's axes, and how far it points above the car's nose.
local function placed(car)
  local from = ac.getCameraPosition() - car.position
  local look = ac.getCameraForward()
  return from:dot(car.look), from:dot(car.up), from:dot(car.side), degrees(look:dot(car.up))
end

-- The plain track, only while PLAIN exists: a kerb along both edges and grass beyond it, as on
-- the MuJoCo track, no scenery, and MuJoCo's road pattern. Silverstone's run-off is the same
-- asphalt as its road, so without the edges the picture often has none. And the fly judges its
-- speed by the pattern going past: it brakes when it is too fast in MuJoCo, and stops braking
-- there too when the pattern is faded (docs/assetto-corsa-training.md).
-- STRIPS is from scripts/ac_view_edges.py: SIDE points a side on each line, left edge outwards
-- (the edge, the kerb's outer side, then grass), then the right edge. Nothing is saved, and it
-- goes when PLAIN does or the app reloads.
local PLAIN, STRIPS = LOGS .. 'plain_track.on', LOGS .. 'track_edges.csv'
-- Not AC's own kerbs, which stand higher than these strips, nor the tyre marks on its road.
local GROUND = { asphalt = true, asph_pitlane = true, grass = true, grass_NM = true,
  grass_brd = true, grass_paint = true, ['sand-bordini'] = true, sand_new = true,
  top2 = true, top2_NM = true, IDEAL_LINE = true, ['07 - Default'] = true, PHYSICS = true }
local KERB, GRASS = rgbm(1, 0, 0, 1), rgbm(0, 0.5, 0, 1)
-- MuJoCo's road is a checker, 4 m along the track by half its width: one cross-section a row.
local DARK, LIGHT_GREY = rgbm(0.06, 0.06, 0.06, 1), rgbm(0.25, 0.25, 0.25, 1)
-- Points a line: SIDE each side, then ROAD across the road from left to right edge.
local SIDE, ROAD = 6, 5
local KERB_BANDS, GRASS_BANDS = { { 1, 2 }, { SIDE + 1, SIDE + 2 } }, {}
for i = 2, SIDE - 1 do
  GRASS_BANDS[#GRASS_BANDS + 1] = { i, i + 1 }
  GRASS_BANDS[#GRASS_BANDS + 1] = { SIDE + i, SIDE + i + 1 }
end
-- Metres above AC's ground; cross-sections in one mesh; cross-sections measured in a frame.
local LIFT, CHUNK, PER_FRAME = 0.08, 60, 30
local LIGHT = 0.4  -- share of AC's ambient and sunlight the strips take
local DOWN, UP = vec3(0, -1, 0), vec3(0, 1, 0)

local plain, rows, measured, firstRow, missed, edgeMissed = false, nil, 0, 1, 0, 0
local strips, hidden, shadowless, plainError = nil, {}, {}, 'none'

-- AC's own track coming back in stages (GH-29): PARTS holds words, read while PLAIN exists.
-- "scenery" shows AC's trees, stands and buildings again; "hide:<pattern>" keeps the materials
-- whose lower-case name matches the Lua pattern hidden even so (AC's kerbs and road marks stand
-- above or show through the plain strips). No file is the whole plain track. Every material the
-- plain track would hide is listed in MATERIALS, with its mesh count, to choose the patterns.
local PARTS, MATERIALS = LOGS .. 'plain_parts.txt', LOGS .. 'hidden_materials.txt'
local parts = ''

local function keepsHidden(material)
  if not parts:find('%f[%w]scenery%f[%W]') then return true end
  local name = material:lower()
  for pattern in parts:gmatch('hide:(%S+)') do
    if name:find(pattern) then return true end
  end
  return false
end

local function loadRows(car)
  rows, measured, missed, edgeMissed, firstRow = {}, 0, 0, 0, 1
  local nearest = math.huge
  for line in io.load(STRIPS, ''):gmatch('[^\r\n]+') do
    local values, row = {}, {}
    for value in line:gmatch('[^,]+') do values[#values + 1] = tonumber(value) end
    if #values ~= 4 * SIDE then error('wrong number of points in ' .. STRIPS) end
    for i = 1, 2 * SIDE do row[i] = vec3(values[2 * i - 1], 0, values[2 * i]) end
    for i = 1, ROAD do
      local share, left, right = (i - 1) / (ROAD - 1), row[1], row[SIDE + 1]
      row[2 * SIDE + i] = vec3(left.x + share * (right.x - left.x), 0,
        left.z + share * (right.z - left.z))
    end
    rows[#rows + 1] = row
    local dx, dz = row[1].x - car.position.x, row[1].z - car.position.z
    if dx * dx + dz * dz < nearest then nearest, firstRow = dx * dx + dz * dz, #rows end
  end
  if #rows < 2 or #rows % 2 == 1 then error('need an even number of cross-sections') end
end

-- Each point's height, outwards and round the lap from the car, each looked for near the last:
-- a ray from high up would find bridges and stands.
local function measureRows(car)
  local hit = vec3()
  for _ = 1, PER_FRAME do
    if measured >= #rows then return end
    local row = rows[(firstRow - 1 + measured) % #rows + 1]
    local before = measured > 0 and rows[(firstRow - 2 + measured) % #rows + 1]
    for i = 1, 2 * SIDE + ROAD do
      local near, reach = nil, 1.5
      if i == 1 or i == SIDE + 1 then
        near = before and before[i].y - LIFT or car.position.y
      elseif i == 2 * SIDE + 1 then
        near = row[1].y - LIFT
      else
        near = row[i - 1].y - LIFT
        local dx, dz = row[i].x - row[i - 1].x, row[i].z - row[i - 1].z
        reach = 1 + 0.03 * math.sqrt(dx * dx + dz * dz)  -- the ground may slope
      end
      local from = vec3(row[i].x, near + reach, row[i].z)
      if physics.raycastTrack(from, DOWN, 2 * reach + 1, hit) >= 0 then
        row[i].y = hit.y + LIFT
      else
        row[i].y, missed = near + LIFT, missed + 1
        if i > 2 * SIDE or (i - 1) % SIDE < 2 then edgeMissed = edgeMissed + 1 end  -- the road, edge or kerb
      end
    end
    measured = measured + 1
  end
end

local function addMesh(name, vertices, indices, color)
  local mesh = strips:createMesh(name, name, vertices, ac.IndicesBuffer(indices), false)
  mesh:setMaterialTexture('txDiffuse', color)
  -- A new material takes no light at all until told to.
  mesh:setMaterialProperty('ksAmbient', LIGHT)
  mesh:setMaterialProperty('ksDiffuse', LIGHT)
  mesh:setMaterialProperty('ksSpecular', 0)
  mesh:setShadows(false)
end

local function addStrip(name, bands, color, first, last)
  local count = last - first + 1
  local vertices, indices, at = ac.VertexBuffer(2 * count * #bands), {}, 0
  for _, band in ipairs(bands) do
    for i = 0, count - 1 do
      local row = rows[(first - 1 + i) % #rows + 1]
      vertices:set(at + 2 * i + 1, ac.MeshVertex.new(row[band[1]], UP, vec2()))
      vertices:set(at + 2 * i + 2, ac.MeshVertex.new(row[band[2]], UP, vec2()))
      if i > 0 then
        local a, b, c, d = at + 2 * i - 2, at + 2 * i - 1, at + 2 * i, at + 2 * i + 1
        -- Both windings, so it shows from above whichever way the edge runs.
        for _, index in ipairs({ a, b, c, b, d, c, c, b, a, c, d, b }) do
          indices[#indices + 1] = index
        end
      end
    end
    at = at + 2 * count
  end
  addMesh(name, vertices, indices, color)
end

-- One colour of the road's checker: every other cell, the halves out of step.
local function addCells(name, color, parity, first, last)
  local vertices, indices, at = {}, {}, 0
  local half = (ROAD - 1) / 2
  for station = first, last - 1 do
    local near, far = rows[(station - 1) % #rows + 1], rows[station % #rows + 1]
    for band = 1, ROAD - 1 do
      if (station + (band > half and 1 or 0)) % 2 == parity then
        local a, b = 2 * SIDE + band, 2 * SIDE + band + 1
        for _, point in ipairs({ near[a], near[b], far[a], far[b] }) do
          vertices[#vertices + 1] = ac.MeshVertex.new(point, UP, vec2())
        end
        for _, index in ipairs({ 0, 1, 2, 1, 3, 2, 2, 1, 0, 2, 3, 1 }) do
          indices[#indices + 1] = at + index
        end
        at = at + 4
      end
    end
  end
  addMesh(name, ac.VertexBuffer(vertices), indices, color)
end

local function showPlain()
  strips = ac.findNodes('trackRoot:yes'):createNode('fly_edges', false)
  for first = 1, #rows, CHUNK do
    local last = math.min(first + CHUNK, #rows + 1)  -- one shared cross-section, so no gaps
    addStrip('fly_grass_' .. first, GRASS_BANDS, GRASS, first, last)
    addStrip('fly_kerb_' .. first, KERB_BANDS, KERB, first, last)
    addCells('fly_dark_' .. first, DARK, 0, first, last)
    addCells('fly_light_' .. first, LIGHT_GREY, 1, first, last)
  end
  local meshes, counts = ac.findNodes('trackRoot:yes'):findMeshes('?'), {}
  for i = 1, #meshes do
    local material = meshes:materialName(i)
    if not GROUND[material] and not meshes:name(i):find('^fly_') then
      counts[material] = (counts[material] or 0) + 1
      local mesh = meshes:at(i)
      if mesh:isVisible() and keepsHidden(material) then
        mesh:setVisible(false)
        hidden[#hidden + 1] = mesh
      elseif mesh:isVisible() then
        -- MuJoCo's scenery casts no shadow on its road, and AC's stands darken the checker.
        mesh:setShadows(false)
        shadowless[#shadowless + 1] = mesh
      end
    end
  end
  local lines = {}
  for material, count in pairs(counts) do lines[#lines + 1] = material .. ',' .. count end
  table.sort(lines)
  io.save(MATERIALS, table.concat(lines, '\n'))
end

local function hidePlain()
  if strips then strips:dispose() end
  for _, mesh in ipairs(hidden) do mesh:setVisible(true) end
  for _, mesh in ipairs(shadowless) do mesh:setShadows(true) end
  plain, rows, measured, strips, hidden, shadowless = false, nil, 0, nil, {}, {}
end

-- Reloading the app drops the strips by itself, but not the hidden meshes.
ac.onRelease(hidePlain)

-- The env's practice starts (fly_driver/envs/assetto_corsa.py, start_focus): it writes
-- "id x z dx dz" to MOVE, a place on AC's ground and the way to face, and this puts the car there
-- and writes the id to MOVED. The env then resets the car, which also stops it.
local MOVE, MOVED = LOGS .. 'move.txt', LOGS .. 'moved.txt'
local moved, moveError = nil, 'none'

-- Runs in pcall, like updatePlain.
local function moveCar(car)
  if not io.fileExists(MOVE) then return end
  local id, x, z, dx, dz = io.load(MOVE, ''):match('^(%S+) (%S+) (%S+) (%S+) (%S+)')
  if not id or id == moved then return end
  moved = id
  x, z = tonumber(x), tonumber(z)
  -- shortcut: the ground is looked for 20 m above the car down to 40 m below it, which assumes
  -- no bridge over the place and a flat track (Silverstone); store heights with the env's places
  -- for a hilly one.
  local hit, y = vec3(), car.position.y
  if physics.raycastTrack(vec3(x, y + 20, z), DOWN, 60, hit) >= 0 then y = hit.y end
  physics.setCarPosition(0, vec3(x, y + 0.3, z), vec3(tonumber(dx), 0, tonumber(dz)))
  physics.setCarVelocity(0, vec3())
  io.save(MOVED, id)
end

-- Filming: "id seconds" in REPLAY opens AC's instant replay that far back, "id off" closes it,
-- "id cam N" sets ac.CameraMode N and "id drivable N" ac.DrivableCamera N. "id scan" opens the
-- replay and writes every 33rd frame's place and speed to SCAN; "id seek N" moves to frame N.
-- "id play N" plays from frame N in real time by moving the replay each frame (a seek after the
-- scan stays paused), "id stop" stops it. Runs in pcall.
--
-- While it plays, each update's time, frame, engine, pedals, speed, camera and place are kept, and
-- "stop" writes them to PLAYED: the film's engine sound is made from them.
--
-- Cameras on the fly in the seat (docs/fly-driver.md). "id carcam N" is the car's Nth F6 camera
-- (ac.CameraMode.Car, ac.setCurrentCarCamera), which AC itself fixes to the car, so it does not
-- fall behind at speed as a grabbed camera does. "id flycam x,y,z" or "x,y,z,fov" moves F6 camera 0
-- to look at the fly's head from that many metres to its side, above and ahead of it
-- (ac.accessCarCamera: acc-lua-sdk, common/ac_car_control.lua and lib_carcameradef.lua). "id orbit
-- S" circles the head once in S seconds and "id pushin S" closes in on it from ahead, with a
-- grabbed camera (ac.grabCamera, common/ac_gameplay.lua): for the paused start, where the car
-- stands and the lag does not show. The shot holds its last view until another camera command.
local REPLAY = LOGS .. 'replay.txt'
-- The replay keeps the car hidden (and inactive) as the fly drove it, so each replayed frame shows
-- it again (Dec 3, 2026).
local replayed, replayResult, replayCar = nil, 'none', nil
local SCAN = LOGS .. 'replay_scan.csv'
local scanAt, scanRows = nil, nil
-- AC's replay frames a second at QUALITY LEVEL=3 ("~30Hz"), measured on Dec 3, 2026.
local PLAY_RATE = 33.37
local playFrom, playT = nil, 0
local PLAYED = LOGS .. 'replay_play.csv'
local played = nil
-- Shots of the fly's head, taken to be the driver's eyes: metres from it for the orbit, from and
-- to for the push-in, metres above it, and the field of view in degrees.
-- 0.9 m up looks down into the cockpit: the fly sits low and the bodywork hides it from eye height.
local ORBIT_M, PUSH_FROM_M, PUSH_TO_M, SHOT_UP_M, SHOT_FOV = 2.5, 7, 1.4, 0.9, 40
-- "id glow A" multiplies the fly's ambient and diffuse light by A for filming: its flat dark
-- colours vanish in the cockpit's shade. In memory only; 1 is the model as built.
local glowMeshes = -1
local carCamera, shot = nil, nil

local function endShot()
  if shot then shot.camera:dispose() end
  shot = nil
end

-- Round the head by `turns` while the distance goes from `from` to `to`, in `seconds`.
local function startShot(seconds, turns, from, to)
  if not seconds or seconds <= 0 then error('a shot needs its seconds') end
  endShot()
  local camera, failure = ac.grabCamera('fly_view shot')
  if not camera then error(failure) end
  carCamera = nil
  shot = { camera = camera, t = 0, seconds = seconds, turns = turns, from = from, to = to }
end

-- F6 camera 0 at (x, y, z) metres to the side of, above and ahead of the fly's head, looking at
-- it. In memory only: the car's own camera is back when AC restarts.
local function aimCarCamera(x, y, z, fov)
  if not (x and y and z) or x * x + y * y + z * z == 0 then error('flycam needs x,y,z') end
  local camera, eyes = ac.accessCarCamera(0), ac.getCar(0).driverEyesPosition
  if not camera then error('the car has no F6 camera') end
  local at = camera.transform
  -- A car camera's look faces backwards (lib_carcameradef.lua): from the head to the camera.
  -- Side and up keep the handedness of the matrix AC made.
  local handed = at.up:clone():cross(at.look):dot(at.side) < 0 and -1 or 1
  local look = vec3(x, y, z):normalize()
  -- From straight overhead the picture's top is the car's nose.
  local above = math.abs(look.y) > 0.99 and vec3(0, 0, 1) or vec3(0, 1, 0)
  local side = above:cross(look):normalize() * handed
  at.position = vec3(eyes.x + x, eyes.y + y, eyes.z + z)
  at.look, at.side, at.up = look, side, look:clone():cross(side) * handed
  if fov then camera.fov = fov end
end

-- Runs in pcall, on the updates of a play, a camera change or a shot.
local function film(sim, car, dt)
  if playFrom and sim.isReplayActive then
    local camera, position = ac.getCameraPosition(), car.position
    played[#played + 1] = string.format(
      '%.3f,%d,%.0f,%d,%.3f,%.3f,%.1f,%s,%.6f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f', playT,
      sim.replayCurrentFrame, car.rpm, car.gear, car.gas, car.brake, car.speedKmh,
      tostring(sim.cameraMode), car.splinePosition, camera.x, camera.y, camera.z, position.x,
      position.y, position.z)
  end
  if carCamera then
    -- The mode first and the camera on a later update, until both read back.
    if sim.cameraMode ~= ac.CameraMode.Car then
      ac.setCurrentCamera(ac.CameraMode.Car)
    elseif sim.carCameraIndex ~= carCamera then
      ac.setCurrentCarCamera(carCamera)
    else
      carCamera = nil
    end
  end
  if shot then
    shot.t = math.min(shot.t + dt, shot.seconds)
    local done = math.smoothstep(shot.t / shot.seconds)
    local angle, away = 2 * math.pi * shot.turns * done, shot.from + (shot.to - shot.from) * done
    local head = car.bodyTransform:transformPoint(car.driverEyesPosition)
    local from = head + (car.look * math.cos(angle) + car.side * math.sin(angle)) * away
      + car.up * SHOT_UP_M
    shot.camera.transform.position = from
    shot.camera.transform.look = head - from
    shot.camera.transform.up = vec3(0, 1, 0)
    shot.camera.fov = SHOT_FOV
  end
end

-- Runs in pcall, only while filming: the F6 camera, whether the fly's head (the helmet object,
-- which cars hide in the cockpit camera) is drawn, and the rows a play has kept.
local function filmState(sim, car)
  return string.format('car_camera=%d of %d head=%s played=%d glow=%d', sim.carCameraIndex,
    car.carCamerasCount, tostring(replayCar:findAny('DRIVER:HELMET'):isActive()),
    played and #played - 1 or 0, glowMeshes)
end

local function replay()
  if not io.fileExists(REPLAY) then return end
  local id, what, value = io.load(REPLAY, ''):match('^(%S+) (%S+) ?(%S*)')
  if not id or id == replayed then return end
  replayed = id
  if active and (what == 'carcam' or what == 'flycam' or what == 'orbit' or what == 'pushin') then
    error('not while the fly drives: its view holds the cockpit camera')
  end
  if what == 'stop' then
    playFrom = nil
    if played then io.save(PLAYED, table.concat(played, '\n')) end
    played = nil
  elseif what == 'play' then
    replayCar = ac.findNodes('carRoot:0')
    scanAt, playFrom, playT = nil, tonumber(value), 0
    played = { 'seconds,frame,rpm,gear,gas,brake,speed_kmh,camera_mode,spline,'
      .. 'camera_x,camera_y,camera_z,car_x,car_y,car_z' }
  elseif what == 'off' then
    endShot()
    replayCar, playFrom, carCamera = nil, nil, nil
    replayResult = tostring(ac.tryToToggleReplay(false))
  elseif what == 'cam' then
    endShot()
    carCamera = nil
    ac.setCurrentCamera(tonumber(value))
  elseif what == 'carcam' then
    local index = tonumber(value)
    if not index or index < 0 or index >= ac.getCar(0).carCamerasCount then
      error('no F6 camera ' .. value)
    end
    endShot()
    carCamera = index
  elseif what == 'flycam' then
    local x, y, z, fov = value:match('^([^,]+),([^,]+),([^,]+),?(.*)$')
    aimCarCamera(tonumber(x), tonumber(y), tonumber(z), tonumber(fov))
    endShot()
    carCamera = 0
  elseif what == 'orbit' then
    startShot(tonumber(value), 1, ORBIT_M, ORBIT_M)
  elseif what == 'pushin' then
    startShot(tonumber(value), 0, PUSH_FROM_M, PUSH_TO_M)
  elseif what == 'glow' then
    local level = tonumber(value)
    if not level then error('glow needs a number') end
    -- Every fly material is FLY_<flybody colour> (scripts/cockpit/build_fly_driver_fbx.py).
    local meshes = ac.findNodes('carRoot:0'):findMeshes('material:FLY_?')
    meshes:setMaterialProperty('ksAmbient', 0.5 * level)
    meshes:setMaterialProperty('ksDiffuse', 0.5 * level)
    glowMeshes = meshes:size()
  elseif what == 'drivable' then
    ac.setCurrentDrivableCamera(tonumber(value))
  elseif what == 'scan' then
    replayCar = ac.findNodes('carRoot:0')
    if not ac.getSim().isReplayActive then replayResult = tostring(ac.tryToToggleReplay(true, 30)) end
    scanAt, scanRows = 0, { 'frame,spline,speed_kmh' }
  elseif what == 'seek' then
    ac.setReplayPosition(tonumber(value), 0)
  else
    replayCar = ac.findNodes('carRoot:0')
    replayResult = tostring(ac.tryToToggleReplay(true, tonumber(what)))
  end
end

-- Runs in pcall: an error here must not stop the camera.
local function updatePlain(car, check)
  if check then
    local on, wanted = io.fileExists(PLAIN), io.load(PARTS, '')
    if plain and wanted ~= parts then hidePlain() end  -- rebuilt with the new parts below
    parts = wanted
    if on and not plain then
      plain, plainError = true, 'none'
      loadRows(car)
    elseif not on and plain then
      hidePlain()
    end
  end
  if plain and rows and not strips then
    measureRows(car)
    if measured >= #rows then showPlain() end
  end
end

function script.update(dt)
  local sim, car = ac.getSim(), ac.getCar(0)
  if not car then return end

  local ok, failure = pcall(updatePlain, car, untilCheck - dt <= 0)
  if not ok then
    plainError = tostring(failure):gsub('%s+', '_')
    rows = nil  -- don't try again until PLAIN is removed and put back
  end

  local movedOk, moveFailure = pcall(moveCar, car)
  if not movedOk then moveError = tostring(moveFailure):gsub('%s+', '_') end

  local replayOk, replayFailure = pcall(replay)
  if not replayOk then replayResult = tostring(replayFailure):gsub('%s+', '_') end
  if scanAt and sim.isReplayActive then
    if scanAt > 0 then
      scanRows[#scanRows + 1] = string.format('%d,%.5f,%.1f', sim.replayCurrentFrame,
        car.splinePosition, car.speedKmh)
    end
    if scanAt >= sim.replayFrames then
      io.save(SCAN, table.concat(scanRows, '\n'))
      scanAt = nil
    else
      ac.setReplayPosition(scanAt, 0)
      scanAt = scanAt + 33
    end
  end
  if playFrom and sim.isReplayActive then
    playT = playT + dt
    local at = playFrom + playT * PLAY_RATE
    if at >= sim.replayFrames - 1 then
      playFrom = nil
    else
      ac.setReplayPosition(math.floor(at), at - math.floor(at))
    end
  end
  if replayCar and sim.isReplayActive then
    replayCar:setVisible(true)
    ac.setCarActive(0, true)
  end
  if playFrom or carCamera or shot then
    local filmOk, filmFailure = pcall(film, sim, car, dt)
    if not filmOk then
      replayResult = tostring(filmFailure):gsub('%s+', '_')
      carCamera = nil
      endShot()
    end
  end

  untilCheck = untilCheck - dt
  if untilCheck <= 0 then
    untilCheck = 1
    local on = io.fileExists(FLAG)
    if on and not active and car.speedKmh < 1 and not sim.isInMainMenu then
      local now = ac.getOnboardCameraParams(0)
      saved = ac.SeatParams(now.position:clone(), now.pitch, now.yaw)
      params = ac.SeatParams(now.position:clone(), 0, 0)
      params.position.x = 0
      target = measure(car)
      model = ac.findNodes('carRoot:0')
      active, corrections, frames, drift = true, 0, 0, 0
    elseif not on and active then
      ac.setOnboardCameraParams(0, saved, false)
      ac.resetFirstPersonCameraFOV()
      model:setVisible(true)
      ac.setCurrentCamera(ac.CameraMode.Drivable)
      active = false
    end
  end

  if active then
    if sim.cameraMode ~= ac.CameraMode.Cockpit then
      ac.setCurrentCamera(ac.CameraMode.Cockpit)
      frames = 0
    end
    if math.abs(sim.firstPersonCameraFOV - FOV) > 0.01 then ac.setFirstPersonCameraFOV(FOV) end
    model:setVisible(false)
    frames = frames + 1
    local forward, up, side, pitch = placed(car)
    if corrections < CORRECTIONS and car.speedKmh < 0.5 and frames >= SETTLE then
      -- AC's model axes: y up, z forward.
      params.position.y = params.position.y + (target.up - up)
      params.position.z = params.position.z + (target.forward - forward)
      params.pitch = params.pitch + PITCH_PER_DEGREE * (target.pitch - pitch)
      ac.setOnboardCameraParams(0, params, false)
      corrections, frames = corrections + 1, 0
    elseif corrections == CORRECTIONS and frames >= SETTLE then
      drift = math.max(drift, math.abs(forward - target.forward), math.abs(up - target.up))
    end
  end

  untilState = untilState - dt
  if untilState <= 0 then
    untilState = 2
    local forward, up, side, pitch = placed(car)
    local filming = 'film=off'
    if replayCar then
      local filmOk, text = pcall(filmState, sim, car)
      filming = filmOk and text or 'film=' .. tostring(text):gsub('%s+', '_')
    end
    io.save(STATE, string.format(
      'active=%s corrections=%d fov=%.2f camera_mode=%s now(forward=%.3f up=%.3f side=%.3f '
        .. 'pitch=%.2f) target(forward=%.3f up=%.3f pitch=%.2f) pitch_error=%.2f max_drift=%.3f speed_kmh=%.1f '
        .. 'tc_mode=%s of %s abs_mode=%s of %s gear=%s replay=%s frame=%d of %d replay_result=%s %s '
        .. 'plain=%s edges=%d missed=%d edge_missed=%d hidden=%d plain_error=%s time=%02d:%02d mult=%g '
        .. 'physics=%s moved=%s move_error=%s',
      tostring(active), corrections, ac.getCameraFOV(), tostring(sim.cameraMode), forward, up,
      side, pitch, target and target.forward or 0, target and target.up or 0,
      target and target.pitch or 0, target and pitch - target.pitch or 99, drift,
      car.speedKmh, tostring(car.tractionControlMode), tostring(car.tractionControlModes),
      tostring(car.absMode), tostring(car.absModes), tostring(car.gear),
      tostring(sim.isReplayActive), sim.replayCurrentFrame, sim.replayFrames, replayResult,
      filming,
      tostring(strips ~= nil), strips and #rows or 0, missed, edgeMissed, #hidden, plainError,
      sim.timeHours, sim.timeMinutes, sim.timeMultiplier, tostring(physics.allowed()),
      tostring(moved), moveError))
  end
end
