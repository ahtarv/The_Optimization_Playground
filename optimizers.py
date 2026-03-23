import numpy as np

class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(sel, params, grads):
        return params - self.lr * grads

class Momentum:
    def __init__(self, lr = 0.01, beta=0.9):
        self.lr = lr
        self.beta = beta 
        self.v = None 

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        self.v = self.beta * self.v + (1 - self.beta)*grads
        return params - self.lr * self.v

class RMSProp:
    def __init__(self, lr=0.01, beta=0.9, eps = 1e-8):
        self.lr = lr 
        self.beta = beta 
        self.eps = eps 
        self.s  = None 

    def step(self, params, grads):
        if self.s is None: 
            self.s = np.zeros_like(params)
        self.s = self.beta * self.s + (1-self.beta ) * grads**2
        return params - self.lr * grads/ (np.sqrt(self.s) + self.eps)

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None 
        self.t = 0
    
    def step(self, params, grads):
        if self.m is None:
            self.m = np.zeos_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1-self.beta1) * grads
        self.v = self.beta2 * self.v + (1-self.beta2) * grads**2
        m_hat = self.m/(1-self.beta1**self.t)
        v_hat = self.v/(1-self.beta2**self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        