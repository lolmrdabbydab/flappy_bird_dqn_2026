import numpy as np
import pygame
from pytorch_mlp import MLPRegression
import argparse
from console import FlappyBirdEnv
from collections import deque
import random


# -= Constants =-
NUM_ACTIONS = 2     # jump=0, do_nothing=1 (quit_game=2 ignored - human only)
VEL_NORM = 20.0     # rough cap on |bird_velocity| for normalisin


class MyAgent:
    def __init__(self, show_screen=False, load_model_path=None, mode=None):
        # do not modify these
        self.show_screen = show_screen
        if mode is None:
            self.mode = 'train'  # mode is either 'train' or 'eval', we will set the mode of your agent to eval mode
        else:
            self.mode = mode

        # -= Hyperparams =-
        self.epsilon = 0.1              # eps-greedy explor prob
        self.epsilon_min = 0.01         # floor - keep some explor late
        self.epsilon_decay = 0.999      # slower decay - was too aggressive
        self.discount_factor = 0.95     # gamma
        self.n = 64                     # minibatch size
        self.capacity = 10000           # mem D capacity

        # -= Memory D =-
        # each entry: [phi_t, a_t, r_t, q_t+1] (r/q filled in after obs)
        self.storage = deque(maxlen=self.capacity)

        # -= Networks =-
        # Q (predict + update)
        self.network = MLPRegression(input_dim=5, output_dim=NUM_ACTIONS, learning_rate=1e-3)
        # Q_f (fixed target, periodic sync from Q)
        self.network2 = MLPRegression(input_dim=5, output_dim=NUM_ACTIONS, learning_rate=1e-3)
        # init Q_f's params w Q's
        MyAgent.update_network_model(net_to_update=self.network2, net_as_source=self.network)

        # do not modify this
        if load_model_path:
            self.load_model(load_model_path)

    # -= Helper: BUILD_STATE =-
    # raw state dict -> phi (5 floats, normalised) - relative margins for direct danger signal
    def build_state(self, state: dict) -> np.ndarray:
        sw = state['screen_width']
        sh = state['screen_height']
        bx = state['bird_x']
        by = state['bird_y']
        bh = state['bird_height']
        bv = state['bird_velocity']

        # find next pipe (one ahead of bird, not yet passed)
        next_pipe = None
        for p in state['pipes']:
            if p['x'] + p['width'] >= bx:   # pipe's right edge still in front of bird
                if next_pipe is None or p['x'] < next_pipe['x']:
                    next_pipe = p

        if next_pipe is None:   # no pipe ahead -> no obstacle (full screen)
            pipe_dx = 1.0
            gap_top_y = 0.0     # no top pipe
            gap_bot_y = sh      # no bot pipe
        else:
            pipe_dx = (next_pipe['x'] - bx) / sw
            gap_top_y = next_pipe['top']
            gap_bot_y = next_pipe['bottom']

        # signed safety margins (+ve = safe, -ve = danger zone)
        top_margin = (by - gap_top_y) / sh          # bird below top pipe? +ve safe
        bot_margin = (gap_bot_y - by - bh) / sh     # bird above bot pipe? +ve safe

        phi = np.array([
            by / sh,        # bird y abs (for offscreen awareness)
            bv / VEL_NORM,  # bird vel norm
            pipe_dx,        # x dist to pipe
            top_margin,     # signed dist to top pipe danger
            bot_margin,     # signed dist to bot pipe danger
        ], dtype=np.float32)
        return phi

    # -= Helper: REWARD =-
    # alive: +1 base - 1.5 * |bird_centre - gap_centre|/sh (stronger align shaping)
    # hit_pipe: -5; offscreen: -10 (off-screen worse - agent didn't try)
    def reward(self, state: dict, phi: np.ndarray) -> float:
        dt = state['done_type']
        if dt == 'hit_pipe':
            return -5.0
        if dt == 'offscreen':
            return -10.0
        # alive -> base + alignment shaping
        sh = state['screen_height']
        bird_centre = state['bird_y'] + state['bird_height'] / 2
        # find next pipe for gap centre (mirror build_state logic)
        next_pipe = None
        bx = state['bird_x']
        for p in state['pipes']:
            if p['x'] + p['width'] >= bx:
                if next_pipe is None or p['x'] < next_pipe['x']:
                    next_pipe = p
        if next_pipe is None:
            gap_centre = sh / 2     # no pipe -> aim for screen mid
        else:
            gap_centre = (next_pipe['top'] + next_pipe['bottom']) / 2
        align = abs(bird_centre - gap_centre) / sh  # 0 perfect -> ~1 far
        return 1.0 - 1.5 * align    # reward ~[-0.5, 1.0] - punish off-centre

    # -= Helper: ONEHOT =-
    # action int -> binary mask of len NUM_ACTIONS (mask for fit_step W)
    def onehot(self, a: int) -> np.ndarray:
        w = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if 0 <= a < NUM_ACTIONS:
            w[a] = 1.0
        return w

    def choose_action(self, state: dict, action_table: dict) -> int:
        """
        This function should be called when the agent action is requested.
        Args:
            state: input state representation (the state dictionary from the game environment)
            action_table: the action code dictionary
        Returns:
            action: the action code as specified by the action_table
        """
        phi_t = self.build_state(state)

        if self.mode == 'train':
            if random.random() < self.epsilon:                  # explore
                a_t = random.randint(0, NUM_ACTIONS - 1)
            else:                                               # exploit
                q_vals = self.network.predict(phi_t.reshape(1, -1))[0]
                a_t = int(np.argmax(q_vals))
            # store partial transition; r_t & q_t+1 filled later
            self.storage.append([phi_t, a_t, None, None])
        else:   # eval
            q_vals = self.network.predict(phi_t.reshape(1, -1))[0]
            a_t = int(np.argmax(q_vals))

        return a_t

    def receive_after_action_observation(self, state: dict, action_table: dict) -> None:
        """
        This function should be called to notify the agent of the post-action observation.
        Args:
            state: post-action state representation (the state dictionary from the game environment)
            action_table: the action code dictionary
        Returns:
            None
        """
        if self.mode != 'train':
            return

        phi_next = self.build_state(state)
        r_t = self.reward(state, phi_next)

        # q_t+1 = 0 if terminal else max_a Q_f(phi_next, a)
        if state['done']:
            q_next = 0.0
        else:
            q_vals_f = self.network2.predict(phi_next.reshape(1, -1))[0]
            q_next = float(np.max(q_vals_f))

        # patch last transition in D w r_t & q_t+1
        if len(self.storage) > 0:
            self.storage[-1][2] = r_t
            self.storage[-1][3] = q_next

        # not enough samples yet -> skip fit
        if len(self.storage) < self.n:
            return

        # sample minibatch + build X/Y/W
        idx = np.random.choice(len(self.storage), size=self.n, replace=False)
        X_list, Y_list, W_list = [], [], []
        for j in idx:
            phi_j, a_j, r_j, q_jp1 = self.storage[j]
            if r_j is None or q_jp1 is None:    # skip partial entries
                continue
            w_j = self.onehot(a_j)
            y_j = r_j + self.discount_factor * q_jp1
            y_full = np.zeros(NUM_ACTIONS, dtype=np.float32)
            y_full[a_j] = y_j           # only action col matters - W masks rest
            X_list.append(phi_j)
            Y_list.append(y_full)
            W_list.append(w_j)

        if not X_list:
            return
        X = np.stack(X_list)
        Y = np.stack(Y_list)
        W = np.stack(W_list)
        self.network.fit_step(X, Y, W)  # one grad step on Q

    def save_model(self, path: str = 'my_model.ckpt'):
        """
        Save the MLP model. Unless you decide to implement the MLP model yourself, do not modify this function.

        Args:
            path: the full path to save the model weights, ending with the file name and extension

        Returns:

        """
        self.network.save_model(path=path)

    def load_model(self, path: str = 'my_model.ckpt'):
        """
        Load the MLP model weights.  Unless you decide to implement the MLP model yourself, do not modify this function.
        Args:
            path: the full path to load the model weights, ending with the file name and extension

        Returns:

        """
        self.network.load_model(path=path)

    @staticmethod
    def update_network_model(net_to_update: MLPRegression, net_as_source: MLPRegression):
        """
        Update one MLP model's model parameter by the parameter of another MLP model.
        Args:
            net_to_update: the MLP to be updated
            net_as_source: the MLP to supply the model parameters

        Returns:
            None
        """
        net_to_update.load_state_dict(net_as_source.state_dict())


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--show', action='store_true')   # show pygame window (slow)
    parser.add_argument('--load', type=str, default=None)
    parser.add_argument('--eps_start', type=float, default=None)
    parser.add_argument('--game_length', type=int, default=50)  # ep cap (50=Lv5, 100=Lv6)
    parser.add_argument('--mix', action='store_true')           # mix Lv5+Lv6 training, eval on Lv6
    args = parser.parse_args()

    # -= Training =-
    # game_length: 50 (Lv5) or 100 (Lv6) -> match Gradescope eval setting
    env = FlappyBirdEnv(config_file_path='config.yml', show_screen=args.show, level=args.level, game_length=args.game_length)
    # mix mode -> two envs for random level per ep, eval on Lv6
    if args.mix:
        env5 = FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=5, game_length=50)
        env6 = FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=6, game_length=100)
    agent = MyAgent(show_screen=args.show, load_model_path=args.load)

    # fixed eval seeds -> deterministic, fair compare across snapshots, Gradescope-like
    _eval_rng = random.Random(42)
    EVAL_SEEDS = [_eval_rng.randint(0, 9999) for _ in range(10)]
    # sync Q_f w loaded Q + override eps if continuing training
    if args.load is not None:
        MyAgent.update_network_model(net_to_update=agent.network2, net_as_source=agent.network)
        print(f'Loaded weights from {args.load}')
    if args.eps_start is not None:
        agent.epsilon = args.eps_start
        print(f'Override eps_start = {agent.epsilon}')

    best_eval_mean = -float('inf')      # save model only on eval improvement
    best_eval_max = -float('inf')       # track max too (Lv5 grading uses max)
    sync_every = 5                      # Q_f <- Q every N eps
    clear_every = 5                     # wipe D every N eps (stored q's grow stale)
    eval_every = 50                     # run eval batch every N eps

    # -= Robust eval -> fresh seeds, fixed across runs (Gradescope-like) =-
    # in mix mode -> eval on Lv6 specifically (the bonus target)
    eval_env = env6 if args.mix else env
    def run_eval():
        agent.mode = 'eval'
        sc = []
        for sd in EVAL_SEEDS:
            eval_env.reset_random_seed(sd)
            eval_env.play(player=agent)
            sc.append(eval_env.score)
        agent.mode = 'train'
        return sc

    # -= Init best from loaded model =-
    if args.load is not None:
        init_scores = run_eval()
        best_eval_mean = float(np.mean(init_scores))
        best_eval_max = int(np.max(init_scores))
        print(f'Baseline loaded: mean={best_eval_mean:.2f} max={best_eval_max} scores={init_scores}')

    for episode in range(args.episodes):
        # mix mode -> rand pick Lv5 or Lv6 each ep
        if args.mix:
            train_env = env5 if random.random() < 0.5 else env6
        else:
            train_env = env
        train_env.play(player=agent)

        # env.score has the score value from the last play
        # env.mileage has the mileage value from the last play

        # decay eps
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        # you'd want to clear the memory after one or a few episodes
        if (episode + 1) % clear_every == 0:
            agent.storage.clear()

        # you'd want to update the fixed Q-target network (Q_f) with Q's model parameter after one or a few episodes
        if (episode + 1) % sync_every == 0:
            MyAgent.update_network_model(net_to_update=agent.network2, net_as_source=agent.network)

        # periodic greedy eval -> store best model based on your judgement
        if (episode + 1) % eval_every == 0:
            eval_scores = run_eval()
            mean_eval = float(np.mean(eval_scores))
            max_eval = int(np.max(eval_scores))
            # save if EITHER mean OR max improves (Lv5 cares about max, Lv1-2 about mean)
            improved = mean_eval > best_eval_mean or max_eval > best_eval_max
            if improved:
                best_eval_mean = max(best_eval_mean, mean_eval)
                best_eval_max = max(best_eval_max, max_eval)
                agent.save_model(path='my_model.ckpt')
                print(f'  *** ep {episode+1} new best: mean={mean_eval:.2f} max={max_eval} scores={eval_scores} ***')

        if (episode + 1) % 50 == 0 or episode < 5:
            lvl_tag = ('5' if train_env is env5 else '6') if args.mix else str(args.level)
            print(f'ep {episode+1:4d} | lv{lvl_tag} | tr_sc {train_env.score:3d} | mile {train_env.mileage:5d} | best mean={best_eval_mean:.2f} max={best_eval_max} | eps {agent.epsilon:.4f}')

    # the below resembles how we evaluate your agent
    env2 = FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=args.level)
    agent2 = MyAgent(show_screen=False, load_model_path='my_model.ckpt', mode='eval')

    episodes = 10
    scores = list()
    for episode in range(episodes):
        env2.play(player=agent2)
        scores.append(env2.score)

    print(np.max(scores))
    print(np.mean(scores))
