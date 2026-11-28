import numpy as np



def degrau_bipolar(y_in, theta=0):

    y = np.where(y_in >= theta, 1, -1)

    return y


def tanh(y_in):

    y = np.tanh(y_in)

    return y


def derivada_tanh(y_in):

    f = tanh(y_in)

    d = 1 - f ** 2

    return d


def sigmoide_binaria(y_in):

    x_seguro = np.clip(y_in, -500, 500)

    y = 1 / (1 + np.exp(-x_seguro))

    return y


def derivada_sigmoide_binaria(y_in):

    f = sigmoide_binaria(y_in)

    y = f * (1 - f)

    return y

def sigmoide_bipolar(y_in):

    x_seguro = np.clip(y_in, -500, 500)

    y = (2 * (1 / (1 + np.exp(-x_seguro)))) - 1
    
    return y


def derivada_sigmoide_bipolar(y_in):
    
    f = sigmoide_bipolar(y_in)

    y = 0.5 * (1 - f**2)

    return y


def softsign(y_in):

    y = y_in / (1 + np.abs(y_in))

    return y


def derivada_softsign(y_in):
    
    d = 1 / ((1 + np.abs(y_in))**2)

    return d


def relu(y_in):

    y = np.maximum(0, y_in)

    return y


def derivada_relu(y_in):

    d = np.where(y_in>0, 1, 0)
    
    return d


def leaky_relu(y_in, alfa_neg=0.01):

    lr = np.where(y_in>0, y_in, alfa_neg * y_in)

    return lr


def derivada_leaky_relu(y_in, alfa_neg=0.01):

    dlr = np.where(y_in>0, 1, alfa_neg)

    return dlr


