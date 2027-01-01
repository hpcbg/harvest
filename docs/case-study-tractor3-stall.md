# Case study: the Tractor 3 stall

On 2026-12-31 a tractor of HARVEST's **simulated** farm stopped during a test day and never moved
again. Nobody had injected a fault. The monitoring noticed it, and it also showed a gap in HARVEST
itself: the farm day could not end. This document keeps the case so that anybody can play it again.

No real tractor, charger or implement was involved.

**Since Phase 4B the cause is removed.** A tractor that has no room to couple its trailer where
it stands now pulls out alone and couples where the trailer fits, so the same days are finished
([section 10](#10-after-phase-4b)). The case is kept as it was recorded, and the program below
still plays it: on the engine as it was on that day, and then on the engine as it is now.

**In short**

| | |
| --- | --- |
| What happened | Tractor 3 stood at a charger, was given a task with a trailer, and could not couple the trailer there |
| Cause | No room: at the charger the trailer's outline overlaps the charger's cabinet by up to 0.8 m, and nothing makes the tractor drive away first |
| Noticed after | 45.2 to 46.5 s in six live repeats (median 46.3 s). The limit is 45 s |
| Alerts | one, with the measured reason. A shorter stop of 17 to 20 s on the same day raised none |
| Work | 5 of 6 tasks done. The sixth was neither done nor missed: it stayed assigned at 0 % |
| End of the day | Before: never. Now: closed at midnight as `work_unfinished`, with the task named; the next day's record says which one it continues |

Play it again, in about half a minute and without Docker:

```bash
.venv/bin/python scripts/reproduce_tractor3_stall.py
```

## 1. Scenario and farm

| | |
| --- | --- |
| Farm | `pilot6_grid`: kiwi plantation, 10.5 kW grid connection, no solar panels, two 6.6 kW chargers |
| Tractors | three, 44 kWh each, starting at 80 %, 55 % and 30 %. Tractor 3 is the one with 30 % |
| Work | six tasks with fixed times on 2026-06-01, between 09:00 and 14:00. `task_003` "Bin transport · Block B" needs a bin trailer |
| Engine | Lightweight CPU (kinematic, 4 m/s). The farm clock runs 60 times faster than real time |
| Services | the normal stack in an isolated Compose project: device simulator, Orion-LD, FIWARE mirror (every 2 s), history, alert rules with their default limits |
| Run | `90177975-c773-46b4-8bf0-68aad50ca44d`, farm day 2026-06-02 |

Everything a person did was ordinary: on the first day tractors 2 and 3 were sent to charge; after
midnight "Run another farm day" was clicked; on the second day tractor 3 was sent to charge at 08:20
and tractor 2 at 15:00.

## 2. What happened

Farm time of the second day. One farm minute is one real second.

| Farm time | Event |
| --- | --- |
| 08:04 | The new day begins. For a few seconds the engine still reads yesterday's device values: charger 2 reports tractor 3. The tractor drives the 12.8 m from its place to charger 2 |
| 08:04 | All six tasks are overdue at once, because their dates are fixed to the day before. `task_003` goes to tractor 3 |
| 08:04 to 08:24 | **First stop.** Tractor 3 stands at charger 2, "travelling", 0 m driven, reason `trailer_no_room_to_couple`. About 20 s: no alert |
| 08:20 | The operator's charging request. The tractor drives to charger 1 and charges from 30 to 100 % |
| 10:16 | The other five tasks are done, by tractors 1 and 2 |
| 14:47 | **Second stop.** Charging ends. The assignment is still valid, the tractor is again to couple a trailer where it stands, and cannot. It never moves again, 72 m from its task |
| about 15:33 | The alert opens, some 46 real seconds later (calculated; see [section 5](#5-how-long-it-took-to-notice)) |
| 24:00 | The day should end. It did not ([section 6](#6-effect-on-the-work-and-on-the-end-of-the-day)) |

## 3. Why

The trailer is coupled where the tractor stands when it starts its task. The engine first checks
whether the trailer, behind the tractor in its present direction, would touch anything. At a
tractor's own place it never does. At a charger it depends on the direction the tractor arrived in:

| Place | Directions with room, of 72 tried | Tightest direction |
| --- | --- | --- |
| Tractor 3's own place | 72 | 8.6 m free |
| Charger 1 | 61 | overlaps the charger's cabinet by 0.82 m |
| Charger 2 | 55 | overlaps the depot's grid cabinet by 0.83 m |

In the recorded day the overlap was 0.81 m at charger 2 and 0.73 m at charger 1. The engine then
waits for room, but the room depends only on the tractor itself, so waiting cannot help.

**The controls.** The same day was played with one condition removed at a time:

| Case | Tasks done | Stall |
| --- | --- | --- |
| `recorded`: as it happened | 5 of 6 | 17 s, then to the end |
| `shortest`: nobody charges on the second day | 5 of 6 | from the first minute |
| `first_day`: the same calendar day again, tasks not overdue | 5 of 6 | from 09:00, when the work is due |
| `one_day`: **no restart at all**, only a charge before 09:00 | 5 of 6 | from 09:00 |
| `other_farm`: the agrivoltaic farm, one ordinary day with two charges | 5 of 6 | from 13:55 |
| `not_charged`: tractor 3 did not charge the day before | 6 of 6 | none |
| `devices_first`: the devices were reset before the engine started | 6 of 6 | none |
| `no_trailer`: the same task without its trailer | 6 of 6 | none |

So the cause is **a tractor at a charger that is given a task with a trailer**. How it came to stand
there does not matter. Two things that looked like causes at first are not: the outdated device
values are only one way to get there, and the overdue tasks only decide when it begins. The first
explanation of the recorded day held both to be necessary; the cases `first_day` and `one_day`
disproved it.

## 4. What the monitoring saw

Each signal comes from the engine through Orion-LD into the history, about once a second or every
two seconds:

| Signal | Value during the stall |
| --- | --- |
| `motion.distance_m` (odometer) | 18.81 m, unchanged |
| `motion.activity` | `travelling` |
| `motion.task` | `task_003` |
| `motion.blocked`, `motion.blocked_reason` | true, `trailer_no_room_to_couple` |
| `motion.distance_to_task_m` | 72.47 |
| `motion.contact_with` | `none` |
| `tractor.soc_pct` | 100 |

The rule `tractor.stalled` judges only the odometer: assigned to travel, more than 3 m from the
target, and less than 1 m driven for 45 s. The reason is added because the engine measured it; without
a measurement the alert says "No obstruction was measured".

> **Tractor 3 has made no progress for 2506 seconds while assigned to travel**
> Task task_003, 72 m from the target. The simulator reports it blocked: trailer no room to couple.

There was one alert for the whole stall (the duration in its title grows), severity *warning*. No other
alarm followed from it. The alert changes nothing on the farm: HARVEST does not free the tractor,
give the task to another one or stop the day.

## 5. How long it took to notice

"Detected" is the moment the rule raised the alert. The recorded alert of 2026-12-31 did not store it;
the field `seconds_to_detect` exists because of this case. The time was therefore measured six more
times on the live stack, with the readings arriving over ROS 2 and DDS once a second:

| Repeat | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Seconds from standing blocked to the alert | 46.5 | 46.1 | 46.5 | 46.0 | 46.4 | 45.2 |
| Seconds until the alert could be read from the API | 46.6 | 47.2 | 46.7 | 47.1 | 46.5 | 45.2 |

In virtual time, for every offset between engine and readings:

| Readings every | Limit | Time to the alert | Mean |
| --- | --- | --- | --- |
| 1 s (ROS 2) | 45 s | 45.0 to 45.8 s | 45.4 s |
| 2 s (HTTP mirror) | 45 s | 46.0 to 47.8 s | 46.9 s |
| 2 s | 15 s | 16.3 to 17.7 s | 17.0 s |
| 2 s | 30 s | 30.3 to 31.7 s | 31.0 s |
| 2 s | 60 s | 60.3 to 61.7 s | 61.0 s |
| 2 s | 90 s | 90.3 to 91.7 s | 91.0 s |

The delay is the limit plus one to two readings. Transport adds milliseconds
([measured separately](dds-fiware-experimental-validation.md#5-latency-and-delivery)). Whoever
wants to know sooner has to lower the limit.

**Is 45 s a good limit?** 24 whole days were played on four farm profiles, 12 with each CPU engine,
and every standstill of 5 s or longer "while travelling" was listed
([evidence](evidence/standstills.json), `scripts/measure_standstills.py`):

| | Standstills of tractors that were fine | Standstills of tractors that were stuck |
| --- | --- | --- |
| Lightweight | none reached 5 s | 602 s, this very stall on the agrivoltaic farm |
| MuJoCo | 6 to 16 s, all without a measured obstruction | 42 to 602 s, all but one of them 110 s or more |

45 s is almost three times the longest normal standstill and below every lasting one. The one of 42 s
was a piece of a longer jam, in which two tractors in contact shoved each other a little. With these
engines 30 s would also separate them. A real tractor, which waits at gates and turns slowly, needs
its own measurement; the limit is set in `config.yaml` under `analytics.rules`.

## 6. Effect on the work and on the end of the day

**Tasks.** Five of six were done, all by 10:16. `task_003` was not: the scheduler kept it assigned
to the tractor that could not move and offered it to no other. It never became "missed" either,
because the scheduler marks only tasks as missed that nobody has in hand. An operator who looks for
missed tasks alone would have seen none.

**The day.** HARVEST starts the next day only when no task is in transit or being worked on, so that
midnight does not cancel work in progress. A tractor that cannot move is "in transit" for ever:

| | Before | Now |
| --- | --- | --- |
| End of the day's record | none. When it was captured after 48 real minutes, the same day was at farm minute 3,391, which is 08:31 two days later | midnight, farm minute 1440 |
| Reason stored | – | `work_unfinished`, outcome *partial* |
| `task_003` | assigned | assigned, 0 %, tractor 3, reason `trailer_no_room_to_couple`, 956 farm minutes without progress |
| Energy imported in "the day" | 203.8 kWh and growing | 116.9 kWh, what was imported until midnight |
| Energy per finished task | 40.8 kWh and growing | 23.4 kWh |
| The next day | never recorded | recorded as `carried_over`, with a link to the day it continues |

Only the record is cut. The scheduler, the assignment and the tractor are left as they were.

The columns "Now" come from playing the recorded day again. It was also confirmed live: the sixth
repeat of [section 5](#5-how-long-it-took-to-notice) was left alone until midnight
(run `1b0aa239-a889-4210-ab3e-6b456637d563`, readings over ROS 2 and DDS, 100 % of the day observed).
Tractor 3 stood blocked for 899.5 farm minutes. At farm minute 1440 the day was closed as
`work_unfinished`, partial, with 5 of 6 tasks completed, none missed and `task_003` named with its
tractor and reason. The next day opened at farm minute 0 as `carried_over` and points back to it. The
stall raised one alert, 45.2 s after it began.

![The closed day in the Analytics tab: tractor 3 is blocked from 09:01 to midnight, its task is drawn as unfinished, and one alert covers the whole time](media/analytics/tractor3-stall-closed-day.jpg)

The rule (`harvest_integrations/runs.py`): after midnight, a day whose work in hand has made no
progress for 60 farm minutes is closed; one that still moves gets 6 more farm hours at most. A day
that simply works late is not cut. Nothing is written as completed or missed by this.

## 7. Repeat it

**In virtual time** (the numbers above; no Docker, no network):

```bash
.venv/bin/python scripts/reproduce_tractor3_stall.py --report result.json   # all cases
.venv/bin/python scripts/reproduce_tractor3_stall.py --case one_day --no-delays
.venv/bin/python -m unittest tests.test_case_tractor3_stall                  # and compare with the evidence
```

It uses the real device model, scheduler, engine, farm layout, run recorder, mirror, history and rules.
Only the clock is moved by hand, and the parts call each other directly instead of over the network
([`tests/support/virtual_farm.py`](../tests/support/virtual_farm.py)). The played day agrees with the
recorded one in every task event, in order and within 3 farm minutes, and in the imported energy.

**On the live dashboard:** start *Lightweight CPU* with *Pilot 6 · grid*. Before 09:00 farm time send
tractor 3 to charge and wait until it stands at the charger:

```bash
curl -X POST http://localhost:8765/api/fleet/command -H 'Content-Type: application/json' \
     -d '{"commands": [{"type": "request_charge", "target_id": "tractor_3"}]}'
```

Click *Run another farm day*. At 09:00 the tractor is given `task_003` and stops; the alert appears in
Analytics about 46 s later. **This holds for HARVEST as it was on 2026-12-31.** Since Phase 4B the
tractor pulls out and the day goes on, so the live dashboard no longer shows the stall; the program
above still does, on the engine as it was.

**Evidence:** [`evidence/tractor3-stall.json`](evidence/tractor3-stall.json) holds the recorded
readings, events and alert, the six repeats, the live closing at midnight, and the results of every
case.

## 8. What was left alone

Not implemented, on purpose: freeing the tractor, giving its task to another one, or avoiding other
tractors. Three weaknesses of the present simulation were found and are only documented:

1. A trailer is coupled wherever the tractor stands, and nothing makes it move to where there is room.
2. "Run another farm day" starts the engine before the simulated devices have been reset, so it acts on
   yesterday's values for some seconds.
3. The tasks of the Pilot 6 profiles have fixed dates. On every later farm day they are overdue from the
   first minute.

Any one of these would have prevented the recorded stall: drive to free ground before coupling; give
trailer tasks only to tractors that are not at a charger; reset the devices first. Only the first two
remove the cause.

Since then (Phase 4B), the first of the three was changed, and with it the cause is gone: see
[section 10](#10-after-phase-4b). The other two are as they were.

## 9. Limits of this study

- One kind of stall, in a simulation. It says nothing about how often real tractors stop, or why.
- The reason was available because the engine knows it. A real tractor would report the standing
  odometer, and perhaps nothing else.
- The detection times hold for readings every 1 or 2 s. A slower source adds its own period.
- Six live repeats show that the time is stable. They are too few for a statement about rare delays.

## 10. After Phase 4B

The stall was a property of every engine of that day: a tractor with no room to couple its trailer
where it stood, stood. Now it pulls out along its route, alone, and couples where the trailer fits
with 0.3 m to spare; it gives up only after 25 m (`COUPLE_REACH_M` in
[`farm/trailer.py`](../harvest_integrations/farm/trailer.py)). In MuJoCo, where a bay is left
backwards, the trailer is coupled at the bay's gate
([charging bays in MuJoCo](live-farm-simulation.md#charging-bays-in-mujoco)).

The recorded day is therefore played twice:

| | Engine as recorded (no pulling out) | Engine as it is now |
| --- | --- | --- |
| The recorded day, and the four other days in which the tractor stood | 5 of 6 tasks, closed at midnight as `work_unfinished` | 6 of 6 tasks, closed as `next_day` (complete) |
| Lasting stops | one, to the end of the day | none |
| Alerts | one, 45 to 47 s after it stood | none |

"As recorded" is one number: how far a tractor may pull out to couple, which was none. Everything
else in the replay is today's code, so the monitoring is still checked against a real stall: one
alert, with the measured reason, inside the same 45 to 49 s. The results of both engines are in
[`evidence/tractor3-stall-after-4b.json`](evidence/tractor3-stall-after-4b.json); the evidence of
the recorded day itself, [`evidence/tractor3-stall.json`](evidence/tractor3-stall.json), is
unchanged.

What this does not show: that no tractor can stand for another reason. Two tractors that meet can
still block each other, and a tractor whose battery is empty stops where it is
([return to charge](live-farm-simulation.md#return-to-charge) prevents the second, while it is on).
