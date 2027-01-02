import gymnasium as gym
import numpy as np

class CartPoleEnv:
    def __init__(self,render_mode=None,max_steps=500,seed=None):
        self.env=gym.make("CartPole-v1",render_mode=render_mode)
        self.max_steps=max_steps
        self.seed=seed
        self.observation_space=self.env.observation_space
        self.action_space=self.env.action_space

    def reset(self):
        obs,info=self.env.reset(seed=self.seed)
        return obs,info
    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        if terminated and not truncated:
            reward=-10.0
        return obs,reward,terminated,truncated,info
    def close(self):
        self.env.close()

def normalised_state(obs):
    #obs=[cart_pos,cart_velocity,pole_angle,pole_vel]
    return np.array([obs[0]/2.4,obs[1]/3.0,obs[2]/0.21,obs[3]/3.0],dtype=np.float32)

    
        