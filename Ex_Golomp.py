import math

def exp_golomb_unsigned_length(k):
    return 2 * math.floor(math.log2(k + 1)) + 1


def exp_golomb_signed_length(v):
    if v > 0:
        k = 2 * v - 1
    else:
        k = -2 * v

    return exp_golomb_unsigned_length(k)


def exp_golomb_triple_length(triple):
    run, level, last = triple

    return (
        exp_golomb_unsigned_length(int(run))
        + exp_golomb_signed_length(int(level))
        + 1
    )