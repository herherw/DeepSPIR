"""Shared feature-processing operations for DeepSPIR."""

from collections import Counter

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {
    amino_acid: index
    for index, amino_acid in enumerate(AMINO_ACIDS)
}
ESMC_EMBEDDING_DIM = 1152


def normalize_protein_sequence(sequence):
    """Normalize a protein sequence used by DeepSPIR features."""
    normalized = "".join(str(sequence).split()).upper()
    if len(normalized) < 6:
        raise ValueError(
            "Sequence length must be at least 6 to compute "
            "CKSAAP-ESMC for gaps 0 through 4"
        )
    return normalized


def amino_acid_composition(sequence):
    """Calculate frequencies of the 20 standard amino acids."""
    if not sequence:
        raise ValueError("Cannot calculate AAC for an empty sequence")
    counts = Counter(sequence)
    return np.asarray(
        [counts.get(amino_acid, 0) / len(sequence)
         for amino_acid in AMINO_ACIDS],
        dtype=np.float32,
    )


def dipeptide_composition(sequence):
    """Calculate frequencies of the 400 ordered dipeptides."""
    if len(sequence) < 2:
        raise ValueError(
            "Dipeptide composition requires at least two residues"
        )
    counts = Counter(
        sequence[index:index + 2]
        for index in range(len(sequence) - 1)
    )
    total = len(sequence) - 1
    return np.asarray(
        [counts.get(first + second, 0) / total
         for first in AMINO_ACIDS
         for second in AMINO_ACIDS],
        dtype=np.float32,
    )


def align_esmc_embedding(raw_embedding, sequence, protein_id):
    """Remove optional ESM-C boundary tokens and align rows to residues."""
    embedding = np.asarray(raw_embedding)
    if embedding.ndim != 2:
        raise ValueError(
            f"{protein_id}: expected a two-dimensional ESM-C embedding; "
            f"observed {embedding.shape}"
        )

    sequence_length = len(sequence)
    embedding_length = embedding.shape[0]
    if embedding_length == sequence_length + 2:
        embedding = embedding[1:-1]
        status = "stripped_BOS_EOS"
    elif embedding_length == sequence_length:
        status = "already_residue_only"
    else:
        raise ValueError(
            f"{protein_id}: ESM-C row count {embedding_length} is neither "
            f"L={sequence_length} nor L+2={sequence_length + 2}"
        )

    if embedding.shape[1] != ESMC_EMBEDDING_DIM:
        raise ValueError(
            f"{protein_id}: expected ESM-C dimension "
            f"{ESMC_EMBEDDING_DIM}; observed {embedding.shape[1]}"
        )

    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    return embedding, status


def cksaap_esmc_embedding(sequence, embedding, max_gap=4):
    """Build the residue-aligned CKSAAP-ESMC representation."""
    embedding = np.asarray(embedding, dtype=np.float32)
    if embedding.ndim != 2:
        raise ValueError(
            "CKSAAP-ESMC requires a two-dimensional embedding; "
            f"observed {embedding.shape}"
        )
    if not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer")

    sequence_length, embedding_dim = embedding.shape
    if sequence_length != len(sequence):
        raise ValueError(
            "Sequence and embedding lengths differ for CKSAAP-ESMC input: "
            f"sequence={len(sequence)}, embedding={sequence_length}"
        )

    output = np.zeros(
        (max_gap + 1, embedding_dim, 20, 20),
        dtype=np.float32,
    )
    for gap in range(max_gap + 1):
        pair_count = sequence_length - gap - 1
        if pair_count <= 0:
            raise ValueError(
                f"Sequence length {sequence_length} cannot support gap={gap}"
            )

        for left_position in range(pair_count):
            right_position = left_position + gap + 1
            left_index = AA_TO_INDEX.get(sequence[left_position])
            right_index = AA_TO_INDEX.get(sequence[right_position])

            # Unknown residues remain in the normalization count but are not
            # assigned to any of the 400 standard amino-acid pair cells.
            if left_index is None or right_index is None:
                continue

            output[gap, :, left_index, right_index] += 0.5 * (
                embedding[left_position] + embedding[right_position]
            )

        output[gap] /= float(pair_count)

    return output.reshape(
        (max_gap + 1) * embedding_dim,
        20,
        20,
    )
