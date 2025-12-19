# import math
# import numpy as np
#
# def f(x,y,z):
#     return x**2 + 2*y**2 + 3*z**2
#
# def derivative(f, p):
#     res = []
#     h = 1e-6
#     for i in range(len(p)):
#         p_h = p.copy()
#         p_h[i] += h
#         df = f(*p_h) - f(*p)
#         res.append(df / h)
#     return res
#
# x0 = np.random.randint(0, 100, 3).tolist()
# allow = 0.000001
# lr = 0.05
# x1 = x0 - lr*np.array(derivative(f, x0))
# y0 = f(*x0)
# y1 = f(*x1)
# while (y1 > allow):
#     x0 = x1
#     y0 = y1
#     x1 = x0 - lr*np.array(derivative(f, x0))
#     y1 = f(*x1)
# print("Minimum found at: ", x1)
# print("The minimum value is: ",f(*x1))


import numpy as np

def f(*args):
