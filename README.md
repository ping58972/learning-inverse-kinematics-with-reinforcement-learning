# Learning Inverse Kinematics with Reinforcement Learning

I trained a simulated seven-joint Forte arm to reach target positions and orientations using imitation learning and reinforcement learning. Initializing PPO with expert demonstrations raised the observed final training-curve success from **35% to 77%** on a 100-target validation subset. A restarted numerical IK controller remained the strongest controller in the larger comparison.

[![Learned reaching policy above and restarted numerical IK below on the same target](media/preview.gif)](media/learned-policy-vs-numerical-ik.mp4)

## Run the standalone demo

The runnable project uses a standalone seven-axis kinematic arm with bounded position commands and a geometric floor check. It generates reachable and random-box targets, builds demonstrations with restarted numerical IK, and supports both behavior cloning followed by PPO and PPO from scratch. The Forte results below were measured in a separate MuJoCo setup.

From the repository root, create and activate a Python virtual environment, then install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the numerical baseline and evaluate the included PyTorch checkpoints on newly generated targets.

```bash
python reaching.py compare --checkpoint checkpoints/clone-ppo.pt --output runs/clone-comparison
python reaching.py compare --checkpoint checkpoints/ppo.pt --output runs/ppo-comparison
```

On 80 new reachable targets, the bundled cloning-plus-PPO policy reached 100% success and the PPO-only policy reached 35%. On 80 random box targets they reached 55.0% and 1.2%, respectively. The restarted numerical IK benchmark reached 100% and 58.8% on the same sets. Both policies were trained for 140,000 PPO interactions. The cloned policy also used 360 demonstrations.

Train both approaches, using separate directories to keep the metrics and checkpoints.

```bash
python reaching.py train --initialization clone --output runs/clone
python reaching.py train --initialization fresh --output runs/fresh
```

The [reaching CLI](reaching.py) generates its own data and writes evaluation tables and plots. Its standalone success condition is 25 mm of position error, 0.20 rad of orientation error, and no floor crossing during the episode. The [arm geometry and IK](arm.py) and [PPO update](ppo.py) are included.

## What I built

- Built a target-generation pipeline using joint-space sampling, forward kinematics, task-region filters, and checks for floor and self-collision. Also sampled poses directly inside a Cartesian box to test how target generation changes the distribution.
- Designed and compared linear, inverse, combined, and custom reward variants. Measured final position and orientation separately to identify behaviors that a single reward score could hide.
- Tested supervised pose-to-joint regression and diagnosed ambiguity from multiple joint solutions. Relabeled targets from a common ready pose and generated **85,560 observation/action pairs** from **2,852** closed-loop demonstrations. Used the demonstrations to clone the expert policy, then fine-tuned it with PPO.
- Benchmarked the learned controller against damped numerical IK with up to three attempts and joint PD tracking, across validated reachable targets and randomly sampled box targets.

The project used a supplied Forte arm model, Gymnasium environment, numerical IK and PPO scaffolding. My contributions were the data generation, reward experiments, expert dataset and imitation workflow, and controller comparison.

![Workflow from collision-filtered target sampling through expert demonstrations, cloning, PPO, and benchmarking](media/method.png)

## What the experiments showed

| Experiment | Result |
| --- | --- |
| Reachable target generation | Kept 3,000 of 3,394 in-region samples. Ground collisions rejected 394. A total of 658,405 joint-space draws were needed. |
| Multiple IK solutions | 95% of sampled poses in the redundancy probe had at least two distinct solutions. Direct regression achieved 0% success on its test poses. |
| Consistent supervised labels | IK from the common ready pose converged on 2,852 of 3,000 training targets. Direct regression from these labels reached 4.7% test success. |
| Reward comparison at 798,720 training steps | Linear 31%, inverse 0%, combined 35%, and custom 36% on the 100-target validation subset. |
| Imitation followed by PPO | Cloning alone reached 36%. PPO fine-tuning reached 77% at the end of the saved run. |
| Target distribution | On all 300 validated and 300 box targets, the saved checkpoint trained on validated targets scored 38.3% and 27.0%, respectively. The box-trained counterpart scored 43.0% and 36.7%. |

![Success during training by reward or demonstration initialization, and final success on two target sets](media/benchmark.png)

## Controller comparison

Success means the final tool position is within **20 mm** and orientation error is below **0.20 rad** at the end of a 0.6 s episode. Each target set contains 300 poses. The box sample can include targets outside the arm's feasible workspace. The larger comparison uses the available evaluation pools, which overlap with targets used to monitor training.

| Target set | Controller | Success | Median position error | Median rotation error |
| --- | --- | ---: | ---: | ---: |
| Validated reachable | Learned policy | 76.0% | 8.145 mm | 0.068 rad |
| Validated reachable | Restarted IK + PD | 99.0% | 0.058 mm | <0.001 rad |
| Random box | Learned policy | 53.0% | 14.140 mm | 0.086 rad |
| Random box | Restarted IK + PD | 79.3% | 0.145 mm | <0.001 rad |

![Collision filtering counts and success on validated versus randomly sampled targets](media/target-distribution.png)

[Training data (CSV)](training-curves.csv) · [Controller comparison data (CSV)](controller-comparison.csv) · [Target distributions (CSV)](target-distribution.csv)

## Simulation gallery

[Watch both controllers on identical simulated targets (MP4)](media/learned-policy-vs-numerical-ik.mp4)

![Three points in the comparison video showing the learned policy above and numerical IK with PD below](media/simulation-frames.png)

## Skills and tools

| Area | Demonstrated |
| --- | --- |
| Programming | Python, PyTorch, NumPy, Matplotlib, Jupyter/IPython, Pillow |
| Simulation and robot control | MuJoCo, Gymnasium, seven-DOF reaching, pose tracking, joint PD, damped numerical IK, six-dimensional rotation representation, collision filtering |
| Machine learning | Supervised regression, multilayer perceptrons, closed-loop demonstrations, behavior cloning, PPO fine-tuning, reward shaping |
| Data and evaluation | Rejection sampling, stratifying results by target distribution, checking ambiguous labels, policy checkpoints, position/orientation thresholds, validation curves, baseline benchmarking |
| Media | ImageIO/FFmpeg simulation replays and comparative visualizations |

## Résumé summary

Generated **85,560 expert observation/action pairs** for a simulated arm and used behavior cloning with PPO to reach **77% validation success**, compared with **35%** for PPO with the same reward initialized from scratch. Benchmarked both learned and numerical controllers on two pose distributions.

## Related robotics projects

[2D Walking Robot with Reinforcement Learning](https://github.com/ping58972/2d-walking-robot-with-reinforcement-learning) · [Jacobians and Numerical Inverse Kinematics](https://github.com/ping58972/jacobians-and-numerical-inverse-kinematics)
