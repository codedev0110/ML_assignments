# 1.1: King - Man + Woman Analogy
vking = [0.5, 0.8, 0.3]
vman = [0.4, 0.7, 0.2]
vwoman = [0.3, 0.6, 0.1]
vqueen = [0.4, 0.7, 0.2]

def vector_arithmetic(v1, v2, v3):
    result = []
    for i in range(len(v1)):
        result.append(v1[i] - v2[i] + v3[i])
    return result

analogy_r=vector_arithmetic(vking, vman, vwoman)
print("King - Man + Woman =", analogy_r)


def dot_product(u, v):
    product=0
    for i in range(len(u)):
        product += v[i] * u[i]
    return product

def norm(u):
    norm_r = 0
    for j in u:
        norm_r += norm_r+ j**2
    return norm_r**0.5



def cosine_similarity(u, v):
    return dot_product(u, v) / (norm(u) * norm(v))

similarity_result = cosine_similarity(analogy_r, vqueen)
print("Cosine similarity of analogy_r and vqueen   =", similarity_result)

import numpy as np

vking_np = np.array(vking)
vman_np = np.array(vman)
vwoman_np = np.array(vwoman)
vqueen_np = np.array(vqueen)

analogy_np = vking_np - vman_np + vwoman_np
similarity_np = np.dot(analogy_np, vqueen_np) / (np.linalg.norm(analogy_np) * np.linalg.norm(vqueen_np))

print("NumPy analogy result =", analogy_np.tolist())
print("NumPy cosine similarity =", similarity_np)
