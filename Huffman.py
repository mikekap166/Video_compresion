import heapq
from itertools import count

def huffman_code(probabilities):

    heap = []
    unique = count()

    # Δημιουργία αρχικών κόμβων
    for symbol, probability in probabilities.items():
        heapq.heappush(
            heap,
            (probability, next(unique), symbol)
        )

    if len(heap) == 1:
        return {heap[0][2]: "0"}

    # Δημιουργία δέντρου Huffman
    while len(heap) > 1:

        p1, _, node1 = heapq.heappop(heap)
        p2, _, node2 = heapq.heappop(heap)

        # Χρησιμοποιούμε list για εσωτερικό κόμβο
        new_node = [node1, node2]

        heapq.heappush(
            heap,
            (p1 + p2, next(unique), new_node)
        )

    tree = heap[0][2]
    codes = {}

    def create_codes(node, prefix=""):

        if isinstance(node, list):
            create_codes(node[0], prefix + "0")
            create_codes(node[1], prefix + "1")

        else:
            codes[node] = prefix

    create_codes(tree)

    return codes