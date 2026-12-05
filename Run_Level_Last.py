def run_level_last(coefficients):

    triples = []
    run = 0

    nonzero_positions = [
        i for i, value in enumerate(coefficients)
        if value != 0
    ]

    if len(nonzero_positions) == 0:
        return triples

    last_position = nonzero_positions[-1]

    for i, value in enumerate(coefficients):

        if value == 0:
            run += 1

        else:
            last = 1 if i == last_position else 0

            triples.append((run, int(value), last))

            run = 0

    return triples


coefficients = [9, 0, 0, -16, 0, 4, 0, 0]

print(run_level_last(coefficients))