"""Small Laplacian spatial filter, written directly in NumPy.

Each scalp electrode picks up activity from a wide area of cortex, and the
same far-away activity shows up on C3 and C4 alike. Subtracting the average
of an electrode's four nearest neighbours removes what they share and keeps
what is local to the hand area under that electrode (Hjorth, 1975;
used for ERD by Pfurtscheller & Lopes da Silva, 1999).
"""
import numpy as np

NEIGHBOURS = {
    "C3": ["Fc3", "C5", "C1", "Cp3"],
    "C4": ["Fc4", "C6", "C2", "Cp4"],
}


def laplacian(signal, channels, centres=("C3", "C4")):
    """Return the signal at each centre electrode minus its neighbours' mean.

    signal : array (n_channels, n_samples)
    channels : channel names matching the rows of signal
    Returns an array (len(centres), n_samples), rows in the order of centres.
    """
    rows = []
    for centre in centres:
        neighbour_rows = [channels.index(name) for name in NEIGHBOURS[centre]]
        rows.append(signal[channels.index(centre)]
                    - signal[neighbour_rows].mean(axis=0))
    return np.stack(rows)
