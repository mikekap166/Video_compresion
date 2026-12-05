
# Συναρτηση για να μετατρεπει τα στοιχεια εμφολευμενων λιστων σε ενα tuple

def flatten_triples(data):

    result = []

    for item in data:
        if isinstance(item, tuple):
            result.append(item)
        else:
            result.extend(flatten_triples(item))

    return result