# Formula Fly: presentation script

**Length:** about 14½ minutes (the limit is 10 to 15): 2,201 spoken words at roughly 150 a minute (numbers counted as you'd say them).
**Speakers:** each person reads about the same amount, about 3½ to 3¾ minutes each. The pill at the top right of every slide shows whose turn it is.

| Speaker | Area | Slides | Words | Time |
|---|---|---|---|---|
| **Ryan** | Vision: the fly's eye | 2, 4, 9, 15, 18 | 539 | 3:36 |
| **Elijah Tabor** | The fly's body and brain | 3, 8, 10, 11, 20 | 557 | 3:43 |
| **Payton** | The MuJoCo practice track | 5, 6, 12, 14, 17 | 539 | 3:36 |
| **Joey Russell** | Training | 1, 7, 13, 16, 19, 21 | 566 | 3:46 |

**Structure:** slides 1–8 are the story and demos, about 40% of the talk. Slides 9–20 are the technical part, and slide 21 closes.
`[▶]` means the slide has a video that starts by itself. Keep talking over it.

**Studio (easiest way to record):** run `python3 build/studio.py`. It opens a page in Chrome that shows the slides and the script together. Press record, read the words as they light up, and the slides move on by themselves. Each slide is saved as its own take, so anyone can redo just their slide. **Export video** builds the finished MP4 with every voice in the right place.

**Teleprompter only:** open `teleprompter.html` and press **Space**. The text scrolls at the pace that ends exactly on the total time (14:30 by default).

**Deck only:** open `index.html` in Chrome and press **F** for fullscreen. **→** or **Space** goes forward, **←** goes back.

After editing this script, run `python3 build/teleprompter.py` to update the teleprompter and the studio.

**If a take runs long,** cut in this order:
1. the last paragraph of slide 7 (the honest detail);
2. the last paragraph of slide 11;
3. the last paragraph of slide 17.

---

## Part 1: The story

### 1 · Formula Fly `[▶]` — **Joey**
Hi, I'm Joey Russell. With Ryan, Elijah Tabor and Payton, this is Formula Fly, our final project for CSCI 4220.

We took a computer model of a fruit fly's eye, wired just like a real fly's brain, and taught it to drive a race car around Silverstone. It only gets what it sees. No map, no speedometer, just pixels. It finished 67 laps in Assetto Corsa, a racing game.

Each of us will walk you through the part we built. Ryan did the eye, Elijah did the body, Payton built the practice track, and I did the training.

### 2 · Can a fly's eye drive? — **Ryan**
I worked on the fly's vision. First, some background. A connectome is a wiring map of a brain. It shows which brain cells connect to which. It is not a trained model.

In 2024, a project called FlyWire mapped the whole brain of an adult fruit fly, about 139,000 neurons. Another team built a model called flyvis from the part that handles vision, about 45,000 of those neurons. They showed that the wiring alone predicts how real fly neurons react to what they see. But that model only watched. It never had to control anything.

So our question was simple. Can a vision system wired like a fly's learn to drive a race car from pixels? And does the fly's wiring help?

### 3 · Eye → Brain → Car — **Elijah**
I'm Elijah, and I worked on the fly's body. Neuroscience labs use a setup called a tethered fly. A real fly is held in place, and it steers a virtual world on a screen. We built that setup in software.

Here's how the pieces connect. A camera sits where the driver's head would be. Then our retina, 721 six-sided lenses. Then the fly's motion cells. Then a brain that we train. And then the car. The eye is frozen, so only the brain and a small output layer learn.

One rule held it all together. A picture goes in, and steering, gas and brake come out. So we could swap any piece for a simpler one without breaking the rest.

### 4 · Demo 1: what the fly sees `[▶]` — **Ryan**
Here's a real recorded run on our practice track.

Top left is everything the fly's eye gets: 721 brightness values. That's all the detail a fly sees. Next to it are the T4 and T5 cells, which detect motion. The color shows which way things are moving, and the brightness shows how strongly.

There's no map and no speed readout anywhere here. At the bottom are the steering, gas and brake the fly sends, frame by frame. Watch a corner come up. The motion pattern shifts, and the steering follows. Everything the driver knows comes from that motion.

### 5 · Demo 2: a full lap in MuJoCo `[▶]` — **Payton**
I'm Payton, and I built the practice track in MuJoCo, a physics simulator. This is a full lap at 4× speed. It takes 2:47, and it's driven from vision only.

The track follows the real shape of Silverstone, taken from a public racing database. We built it into a 3D world with curbs, grass and a checkered road.

By the end of training, 60 to 70% of the fly's drives finish a lap. With the randomness turned off, it laps in 157.5 seconds. That's about 5 seconds slower than the teacher it learned from, and the teacher could see everything.

### 6 · Demo 3: into Assetto Corsa `[▶]` — **Payton**
Then we moved the same brain into Assetto Corsa, a real racing game with a laser-scanned Silverstone. And it failed.

On the left is what the fly sees with the game's normal graphics. The road and the area beside it are the same gray. So the edges it learned to steer by just disappeared. It made it 231 meters on average and never finished a lap.

On the right, a small add-on inside the game paints curbs, grass and the checkered road along the real track edges. Now it looks like my practice track. Same brain, no extra training, and it drives 1.8 kilometers, almost 8 times farther.

### 7 · Demo 4: the lap `[▶]` — **Joey**
And this is the result. A fly brain lapping Silverstone in Assetto Corsa, shown at 3× speed.

The fly drove this lap live. We replayed it afterwards with full graphics so you can see it. Every steering and pedal input is the fly's. The small picture shows the simple view it was actually driving on.

This lap is 3:18 from a standing start. Its fastest of 67 laps was 2:54.3.

One honest detail. We filmed it with a little randomness in its actions, the way it drives during training. With the randomness off, it crashed within 40 seconds.

*(Let the lap run, or press → once you've made the point.)*

### 8 · What we can claim — **Elijah**
So what can we claim?

Yes, a frozen model of a fly's eye learned to lap a race track from pixels alone. And it moved to a second, real racing game and kept learning there, in real time.

But it's slow. Its typical lap in Assetto Corsa is 3:07. It crashes at the same 3 corners. And real scenery stops it cold.

And the big one. We have not shown yet that the fly's wiring helps. We built the comparison eyes, but we haven't run them yet. So today, this is a result about the eye. It doesn't tell us if fly wiring beats a normal network.

---

## Part 2: The technical approach

### 9 · From pixels to motion — **Ryan**
Now, how it works, starting with the eye.

Each camera frame is 96 by 96 pixels, at 50 frames a second. We turn it into brightness and map it onto 721 six-sided columns, the same layout as a real fly's eye. The frozen eye model then runs 1 step per frame. We read out the T4 and T5 motion cells: 8 cell types in each of 721 columns, so 5,768 numbers.

If we got the six-sided layout wrong, nothing would crash. It would just be quietly wrong. So a test plays moving stripes to the eye and checks that every motion cell responds to the direction it should. Nothing else gets built until that test passes.

### 10 · The brain — **Elijah**
Those numbers feed the brain. We shaped it like the fly's central complex, the part of its brain that handles navigation.

It has 4,096 simple neurons. 812 of them form a compass ring. Each one boosts its neighbors and quiets the opposite side, like the fly's sense of direction. 3,252 are steering cells. And 32 are outputs, like the nerve cells that carry commands down to the body.

Most neurons only connect to a few others, so it has about 130,000 parameters. That's 310 times fewer than a fully connected layer. One catch: it follows the layout of the fly's central complex, but it isn't copied from FlyWire yet.

### 11 · A fly on a trackball — **Elijah**
Those 32 outputs are where the body comes in. We used flybody, a physics model of the fruit fly from DeepMind and Janelia. We set it up like a real tethered fly.

The wings steer. We reused flybody's trained wing-flapping controller, and the steering command makes the left and right wings beat differently. flybody can't walk on its own yet, so we gave the legs a simple walking pattern on a trackball. How the ball spins becomes the gas and brake.

It works from start to finish, but it runs about 90 times slower than real time. So every result you've seen today skips the body and drives the car straight from the brain.

### 12 · Silverstone, rebuilt in MuJoCo — **Payton**
The practice track is where most of the science happens.

Most people use CarRacing, a simple game viewed from above. We chose MuJoCo instead for one main reason. T4 and T5 detect motion, so the eye needs a driver's view with real motion in it. Things grow as you speed up and slide sideways as you turn. MuJoCo is also what the fly body runs in, so both can share one world.

The track is built from 1,178 points along the middle of Silverstone, 5.9 kilometers long. Training here used 135 million frames over 118,000 drives. That took about 32 hours on 1 RTX 5090.

### 13 · PPO, plus a teacher — **Joey**
I led training. We used PPO, a standard reinforcement learning method, with 2 additions.

The reward is about lap time. The fly gets points for moving forward fast, loses some for cutting curbs, loses more for crashing, and gets a bonus for a full lap. We checked that slowing down to put off a crash never pays.

The first addition is a teacher. It's a classic steering program that can see the car's exact position and speed. During training, an extra loss nudges the fly toward what the teacher would do in the same spot. The fly still drives from pixels only.

The second is coached training. Training runs a few hours at a time, always starting from the best brain so far. Then Claude reads a summary and suggests small changes, and a person approves them.

### 14 · Baseline — **Payton**
Our starting point is plain PPO. Same eye, same brain, same track, and no teacher.

Each bar is one training session. We measure it by the average distance over 50 drives from random starting points. Random starts stop it from just memorizing the first few corners. The gray bars on the left are plain PPO. Over 25 million steps, it never finished a lap. It reached Vale corner over 6,000 times and only got through 9.

Adding the teacher is what broke through. The red bars are sessions with full laps. That's 551 laps in total. The best session made it about 92% of a lap per drive.

### 15 · The ground carried the cues — **Ryan**
Back to the move into Assetto Corsa, because the fix was all in what the eye sees.

Here we test one change at a time. Same brain, the same 12 starting points, and no extra training. Matching the camera and controls alone got 231 meters. A copy trained to imitate the teacher did even worse.

The big jump came from the ground. Curbs and grass alone added about 400 meters, from all 12 starts. The checkered road nearly tripled that. It turns out the checkers are the fly's speedometer. Without them, the fly almost never braked.

### 16 · 43 hours, 4,774 drives — **Joey**
Here's every drive the fly made in Assetto Corsa: 43 hours, in real time. Distance uses a log scale. The white line is the middle drive, and each red tick is a full lap.

Phases A and B use the game's normal look, about 100 meters a drive. C is the painted track, and it jumps right away. But through C and D, still 0 laps.

The problem wasn't the driver. Assetto Corsa can't pause, so every training update ended the drive. Our drives were capped at 164 seconds, shorter than a lap. So no lap could ever count. When we doubled that, the first lap came within 2 hours.

### 17 · Three corners — **Payton**
So where does it fail? This is every crash from a random start, drawn on the track.

62% happen at just 3 corners: Vale, Copse and The Loop. Vale is the worst, with 218 crashes. It's a slow corner right after a fast stretch, and the fly brakes too late. Vale was the wall in MuJoCo too. It's the corner plain PPO reached 6,000 times and only got through 9.

These 3 corners are where its next few seconds of lap time are hiding.

### 18 · Anything moving in the sky — **Ryan**
The other problem is scenery. Here we fade the game's real sky and trees back into the fly's view.

At full strength, the fly stops almost right away. Its typical drive is 5 meters. At 25%, it speeds up and then brakes to a stop. Our best guess is that anything moving above the horizon looks like a reason to brake. On the practice track, the sky was empty.

But at 10%, it adapted overnight. And that's where it set its fastest lap.

### 19 · Three lessons — **Joey**
3 lessons.

1. Watch what your agent actually sees, at full speed. One overnight run trained in the dark, because the game's clock kept running into the night.

2. Offline scores can lie. The copy trained to imitate the teacher had the best score on paper and was the worst driver. Only live tests from the same starting points held up.

3. If your simulator can't pause, how often you train sets the longest drive you can have.

### 20 · Does the fly's wiring matter? — **Elijah**
Next, we want to answer the question we started with.

We'll run the 3 comparison eyes we've built: a small standard network, a random one, and a shuffled copy of the fly's real wiring that keeps the same number of connections per neuron, with 3 runs each. Then we'll wire the brain from FlyWire's real central complex. We'll switch off one cell type at a time, to see which neurons driving really needs. And we want to speed up the body enough to put the fly's legs on the pedals.

### 21 · A fly brain at the wheel `[▶]` — **Joey**
That's Formula Fly, a fly brain at the wheel. Thanks to the teams behind FlyWire, flyvis, flybody, MuJoCo and AssettoCorsaGym. Their work made this possible. The code and paper are linked on screen. Thanks for watching.
