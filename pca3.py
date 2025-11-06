#!/usr/bin/env python3

#pca3 normalized pca with mean subtraction

import sys
import numpy as np

def main():
    # Check command-line arguments
    if len(sys.argv) != 3:
        print("Usage: python3 pca3.py inputfile outputfile")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]

    # Load data from the input file
    data = np.loadtxt(inputfile, delimiter=',')

    # Compute the mean of the data
    mean_vector = np.mean(data, axis=0)

    # Center the data by subtracting the mean
    centered_data = data - mean_vector

    # Compute the norms of the centered data
    norms = np.linalg.norm(centered_data, axis=1)
    nonzero_indices = norms > 0  # Boolean array of indices where norms are not zero

    # Initialize normalized data array
    normalized_data = np.zeros_like(centered_data)

    # Normalize the centered data where norms are non-zero
    normalized_data[nonzero_indices] = centered_data[nonzero_indices] / norms[nonzero_indices][:, np.newaxis]

    # Compute the normalized covariance matrix
    # Covariance matrix C_hat = sum of outer products of normalized vectors
    normalized_covariance_matrix = np.dot(normalized_data.T, normalized_data)

    # Compute eigenvalues and eigenvectors of the normalized covariance matrix
    eigenvalues, eigenvectors = np.linalg.eig(normalized_covariance_matrix)

    # Sort the eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    principal_components = eigenvectors[:, idx[:2]]

    # Project the normalized data onto the top 2 principal components
    projected_data = np.dot(normalized_data, principal_components)

    # Save the projected data to the output file
    np.savetxt(outputfile, projected_data, delimiter=',')

if __name__ == "__main__":
    main()
