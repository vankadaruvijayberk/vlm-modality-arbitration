"""Outcome scoring.

A conflict item has two answer sets: the answers the image supports and the answers
the model's prior supports. An answer's score is the summed log-probability of its
tokens after the prompt. The margin is the score of the image set minus the score of
the prior set, and the image wins when the margin is positive.
"""

import numpy as np

RULES = ("maxsum", "maxnorm", "lse")


def aggregate(sums, lengths, rule="maxsum"):
    """Score of an answer set from the summed log-probabilities of its answers."""
    sums = np.asarray(sums, dtype=float)
    if rule == "maxsum":
        return float(sums.max())
    if rule == "maxnorm":
        return float((sums / np.asarray(lengths, dtype=float)).max())
    if rule == "lse":
        return float(np.logaddexp.reduce(sums))
    raise ValueError(f"unknown rule {rule!r}")


def margin(image_set, prior_set, rule="maxsum"):
    """Image-set score minus prior-set score.

    Each set is a sequence of (summed log-probability, token count) pairs.
    """
    image_sums, image_lengths = zip(*image_set)
    prior_sums, prior_lengths = zip(*prior_set)
    return aggregate(image_sums, image_lengths, rule) - aggregate(prior_sums, prior_lengths, rule)


def image_wins(margins):
    return np.asarray(margins, dtype=float) > 0


def prior_strength(text_only_margins):
    """How strongly the model prefers the prior answer when it sees no image."""
    return -np.asarray(text_only_margins, dtype=float)


def prior_valid(text_only_margins):
    """Items where the text-only model prefers the prior answer, so the image contradicts it."""
    return np.asarray(text_only_margins, dtype=float) < 0
