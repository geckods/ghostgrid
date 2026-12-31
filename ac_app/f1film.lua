-- CSP app: films a replay picture by picture. Puts the replay on a row and the camera on its place, waits until both are drawn, takes the picture.
-- job.json says which; every row is {row, camera x y z, direction x y z, field of view, list of cars to leave out: their place is not known, roll, meshes of the circuit to leave out}. It decides nothing itself.
local dir = ac.getFolder(ac.FolderID.ScriptOrigin)
local job = JSON.parse(io.load(dir .. '/job.json', '{}'))
local sim, state, t0, k, left, cam, places, body = ac.getSim(), 0, 0, 1, 0, nil, {}, {}
function script.windowMain() ui.text(job.mode or 'idle') end
local function say(s) ac.log('f1film: ' .. s); io.save(dir .. '/state.txt', s) end
local function dress()
  for i = 0, sim.carsCount - 1 do
    body[i] = ac.findNodes('carRoot:' .. i)
    if job.halo then local b = body[i]:findNodes('BODYTR'); (b:empty() and body[i] or b):loadKN5(dir .. '/halo.kn5') end
  end
end
local gone = {}
local function clear(names)                             -- a wire fence of the game right in front of a lens that in truth looks past it
  local key = table.concat(names, ','); if key == gone.key then return end
  for _, m in ipairs(gone) do m:setVisible(true) end
  gone = { key = key }; for _, n in ipairs(names) do local m = ac.findMeshes(n); m:setVisible(false); gone[#gone + 1] = m; ac.log('f1film: without ' .. n .. ', ' .. #m) end
end
local function aim(q)
  clear(q[11] or {})
  ac.setReplayPosition(q[1], 0)
  cam.transform.position:set(q[2], q[3], q[4]); cam.transform.look:set(q[5], q[6], q[7]); local r = q[10] or 0; cam.transform.up:set(-q[7] * math.sin(r), math.cos(r), q[5] * math.sin(r)); cam.fov = q[8]; cam.ownShare = 1; cam.dofFactor = 0
  local off = {}; if q[9] then for _, c in ipairs(q[9]) do off[c] = true end end
  for i = 0, sim.carsCount - 1 do
    local on = not off[i]
    if (body[i .. 'on'] ~= false) ~= on then body[i]:getChildren():setVisible(on, false); body[i .. 'on'] = on end     -- the root itself is switched on again by the game
  end
end
function script.update(dt)
  if job.mode == 'record' then
    if state == 0 and sim.gameTime > 2 then ac.tryToStart(true); state = 1; t0 = os.preciseClock() end
    if state == 1 and os.preciseClock() - t0 > 8 then say('done, recorded ' .. sim.replayFrames); state = 2; ac.shutdownAssettoCorsa() end
  elseif job.mode == 'film' then
    if state == 0 and sim.gameTime > (job.settle or 3) then
      local why; cam, why = ac.grabCamera('film'); if not cam then say('no camera: ' .. tostring(why)); state = 9; return end
      ac.setAppsHidden(true); dress(); say('replay ' .. tostring(sim.isReplayActive) .. ', rows ' .. sim.replayFrames .. ', cars ' .. sim.carsCount); state = 1; left = 90; aim(job.shots[1])
    elseif state == 1 then
      aim(job.shots[k]); left = left - 1
      if left <= 0 then
        state = 2; local name = string.format('%s%06d', job.out, k)
        if job.log then local r = { job.shots[k][1] }; for i = 0, sim.carsCount - 1 do local q = ac.getCar(i).position; r[#r + 1] = string.format('%.3f %.3f %.3f', q.x, q.y, q.z) end; places[#places + 1] = table.concat(r, ' ') end
        ac.makeScreenshot(name .. '.part.bmp', { format = ac.ScreenshotFormat.BMP, accumulation = false }, function(err)
          if err then say('picture ' .. k .. ': ' .. err) else io.move(name .. '.part.bmp', name .. '.bmp', true) end
          k = k + 1; left = job.wait or 2
          if k > #job.shots then state = 3; if job.log then io.save(job.out .. 'places.txt', table.concat(places, '\n')) end; say('done'); setTimeout(function() ac.shutdownAssettoCorsa() end, 1) else state = 1 end
        end)
      end
    end
  end
end
