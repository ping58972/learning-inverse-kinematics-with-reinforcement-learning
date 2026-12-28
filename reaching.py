"""Learn closed-loop pose reaching for an original seven-axis kinematic arm."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from arm import HOME, LIMITS, forward, solve
from ppo import ActorCritic, Config, as_tensor, train


ACTION_LIMIT = 0.105
EPISODE_STEPS = 26
OBSERVATIONS = 16
FLOOR = 0.18


def target_pool(n, seed, distribution):
    rng = np.random.default_rng(seed)
    home_points, home_rotation = forward(HOME)
    if distribution == "box":
        return [
            (home_points[-1] + offset, Rotation.from_rotvec(rot).as_matrix() @ home_rotation)
            for offset, rot in zip(rng.uniform(-0.27, 0.27, (n, 3)), rng.uniform(-0.7, 0.7, (n, 3)))
        ]
    targets = []
    for _ in range(40 * n):
        q = np.clip(HOME + rng.normal(0, 0.27, 7), -LIMITS, LIMITS)
        points, rotation = forward(q)
        delta = points[-1] - home_points[-1]
        if points[:, 2].min() >= FLOOR and 0.055 <= np.linalg.norm(delta) < 0.37:
            targets.append((points[-1], rotation))
            if len(targets) == n:
                return targets
    raise RuntimeError("Could not collect the requested reachable targets")


class Reaching(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (OBSERVATIONS,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (7,), dtype=np.float32)

    def __init__(self, targets, reward_style="combined"):
        self.targets = targets
        self.reward_style = reward_style

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.q = HOME.copy()
        self.t = 0
        self.target = options["target"] if options and "target" in options else self.targets[
            self.np_random.integers(len(self.targets))
        ]
        return self.measure()[0], {}

    def measure(self):
        points, rotation = forward(self.q)
        p, r = self.target
        e_position = p - points[-1]
        relative = r @ rotation.T
        angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
        observation = np.r_[self.q / LIMITS, 3 * e_position, relative[:, :2].T.reshape(-1)].astype(np.float32)
        info = {"position_m": np.linalg.norm(e_position), "rotation_rad": angle,
                "below_floor": bool(points[:, 2].min() < FLOOR)}
        info["success"] = info["position_m"] < 0.025 and angle < 0.20 and not info["below_floor"]
        return observation, info

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.q = np.clip(self.q + ACTION_LIMIT * action, -LIMITS, LIMITS)
        self.t += 1
        obs, info = self.measure()
        p, r = info["position_m"], info["rotation_rad"]
        linear = 1.5 - 3.8 * p - 0.65 * r
        precise = 1.25 * np.exp(-18 * p - 2.0 * r)
        if self.reward_style == "linear":
            reward = linear
        elif self.reward_style == "precision":
            reward = precise
        else:
            reward = linear + precise + 0.6 * info["success"]
        reward -= 0.014 * np.sum(action**2)
        reward -= 0.8 * info["below_floor"]
        return obs, float(reward), False, self.t >= EPISODE_STEPS, info


def expert_goal(target, restarts=3, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for i in range(restarts):
        start = HOME if i == 0 else np.clip(HOME + rng.normal(0, 0.35, 7), -LIMITS, LIMITS)
        result = solve(start, *target, max_iter=75, position_tol=0.006, rotation_tol=0.04)
        if result.solved and forward(result.q)[0][:, 2].min() >= FLOOR:
            return result.q, True
        p_error, r_error = result.errors[-1]
        score = p_error + 0.3 * r_error
        if best is None or score < best[0]:
            best = (score, result.q)
    return best[1], False


def expert_action(env, goal):
    return np.clip((goal - env.q) / ACTION_LIMIT, -1, 1).astype(np.float32)


def demonstrations(targets):
    env = Reaching(targets)
    observations, actions = [], []
    used = 0
    for i, target in enumerate(targets):
        goal, solved = expert_goal(target, restarts=2, seed=i)
        if not solved:
            continue
        obs, _ = env.reset(options={"target": target})
        candidate_obs, candidate_actions = [], []
        for _ in range(EPISODE_STEPS):
            action = expert_action(env, goal)
            candidate_obs.append(obs)
            candidate_actions.append(action)
            obs, _, _, _, info = env.step(action)
            if info["below_floor"]:
                break
        else:
            used += 1
            observations.extend(candidate_obs)
            actions.extend(candidate_actions)
    if not used:
        raise RuntimeError("No expert demonstrations passed the floor check")
    print(f"Expert dataset: {used}/{len(targets)} targets, {len(observations)} transitions")
    return as_tensor(np.stack(observations)), as_tensor(np.stack(actions))


def clone(agent, observations, actions, epochs):
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=9e-4)
    for _ in range(epochs):
        for ids in torch.randperm(len(observations)).split(192):
            prediction = torch.tanh(agent.actor(observations[ids]))
            loss = (prediction - actions[ids]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        agent.log_scale.fill_(-1.4)


def evaluate(targets, controller, agent=None, seed=0):
    env = Reaching(targets)
    rows = []
    for index, target in enumerate(targets):
        obs, _ = env.reset(options={"target": target})
        if controller == "ik":
            goal, _ = expert_goal(target, seed=seed + index)
        crossed_floor = False
        for _ in range(EPISODE_STEPS):
            action = expert_action(env, goal) if controller == "ik" else agent.action(obs)
            obs, _, _, _, info = env.step(action)
            crossed_floor |= info["below_floor"]
        rows.append({"target": index, "success": int(info["success"] and not crossed_floor),
                     "position_m": float(info["position_m"]), "rotation_rad": float(info["rotation_rad"]),
                     "crossed_floor": int(crossed_floor)})
    return rows


def summary(rows):
    return (float(np.mean([r["success"] for r in rows])),
            float(np.median([r["position_m"] for r in rows])),
            float(np.median([r["rotation_rad"] for r in rows])))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train_command(args):
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    targets = target_pool(args.targets, args.seed, args.distribution)
    valid = target_pool(args.validation_targets, 14003, "reachable")
    agent = ActorCritic(OBSERVATIONS, 7, args.hidden)
    if args.initialization == "clone":
        clone(agent, *demonstrations(targets), args.clone_epochs)
    torch.save({"weights": agent.state_dict(), "hidden": args.hidden, "steps": 0}, args.output / "initial.pt")
    before = summary(evaluate(valid, "policy", agent))
    print(f"Validation before PPO: {before[0]:.1%} success", flush=True)
    best = None

    def report(policy, index, row, finished):
        nonlocal best
        row["validation_success"] = None
        if index % args.eval_every == 0 or finished:
            success, p, r = summary(evaluate(valid, "policy", policy))
            row["validation_success"] = success
            score = (success, -p, -r)
            print(f'{row["steps"]:>8,} interactions  validation {success:6.1%} '
                  f'position {1000*p:6.1f} mm  angle {r:.3f} rad', flush=True)
            if best is None or score > best:
                best = score
                torch.save({"weights": policy.state_dict(), "hidden": args.hidden, "steps": row["steps"]},
                           args.output / "best.pt")

    history = train(agent, lambda: Reaching(targets, args.reward), args.steps, args.seed,
                    Config(workers=8, horizon=128, epochs=6, learning_rate=2e-4), report)
    torch.save({"weights": agent.state_dict(), "hidden": args.hidden, "steps": history[-1]["steps"]},
               args.output / "final.pt")
    write_csv(args.output / "training.csv", history)
    sampled = [row for row in history if row["validation_success"] is not None]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot([0, *[row["steps"] for row in sampled]],
            [100 * before[0], *[100 * row["validation_success"] for row in sampled]], "o-", color="#087f79")
    ax.set(xlabel="Environment interactions", ylabel="Validation success (%)",
           title="Pose reaching during PPO fine-tuning", ylim=(0, 103))
    ax.grid(alpha=0.2)
    fig.savefig(args.output / "training.png", dpi=150)
    plt.close(fig)


def compare_command(args):
    args.output.mkdir(parents=True, exist_ok=True)
    agent = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        agent = ActorCritic(OBSERVATIONS, 7, checkpoint["hidden"])
        agent.load_state_dict(checkpoint["weights"])
    results = []
    for distribution, seed_offset in [("reachable", 0), ("box", 1)]:
        targets = target_pool(args.targets, args.seed + seed_offset, distribution)
        for controller in (["ik", "policy"] if agent is not None else ["ik"]):
            rows = evaluate(targets, controller, agent, seed=args.seed)
            success, p, r = summary(rows)
            print(f"{distribution:10s} {controller:7s} success {success:6.1%}  "
                  f"position {1000*p:6.1f} mm  angle {r:.3f} rad")
            results.extend({"distribution": distribution, "controller": controller, **row} for row in rows)
    write_csv(args.output / "evaluation.csv", results)
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    labels = sorted({(r["distribution"], r["controller"]) for r in results})
    ax.bar([" / ".join(item) for item in labels],
           [100 * np.mean([r["success"] for r in results if (r["distribution"], r["controller"]) == item])
            for item in labels], color="#087f79")
    ax.set(ylabel="Final success (%)", title="Reaching controller comparison", ylim=(0, 104))
    fig.savefig(args.output / "evaluation.png", dpi=150)
    plt.close(fig)


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--steps", type=positive, default=225_000)
    fit.add_argument("--targets", type=positive, default=320)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--hidden", type=positive, default=96)
    fit.add_argument("--eval-every", type=positive, default=15)
    fit.add_argument("--validation-targets", type=positive, default=40)
    fit.add_argument("--clone-epochs", type=positive, default=35)
    fit.add_argument("--reward", choices=["combined", "linear", "precision"], default="combined")
    fit.add_argument("--distribution", choices=["reachable", "box"], default="reachable")
    fit.add_argument("--initialization", choices=["clone", "fresh"], default="clone")
    fit.add_argument("--output", type=Path, default=Path("runs/reaching"))
    fit.set_defaults(function=train_command)
    compare = commands.add_parser("compare")
    compare.add_argument("--checkpoint", type=Path)
    compare.add_argument("--targets", type=positive, default=80)
    compare.add_argument("--seed", type=int, default=24007)
    compare.add_argument("--output", type=Path, default=Path("runs/comparison"))
    compare.set_defaults(function=compare_command)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.function(args)


if __name__ == "__main__":
    main()
