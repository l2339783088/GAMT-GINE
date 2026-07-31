import os
import csv
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "tm_score_results.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_data", "splits", "similarity_experiments")

TOTAL_SAMPLES = 2600


def create_similarity_splits():
    if not os.path.exists(CSV_FILE):
        print(f"Fatal error: File not found: {CSV_FILE}")
        return

    similar_pool = []
    dissimilar_pool = []

    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Pool_Label'] == 'Similar':
                similar_pool.append(row['PDB_ID'])
            else:
                dissimilar_pool.append(row['PDB_ID'])

    print(
        f"Data loaded: Similar pool {len(similar_pool)} | "
        f"Dissimilar pool {len(dissimilar_pool)}"
    )

    max_similar_needed = int(TOTAL_SAMPLES * 0.5)
    max_dissimilar_needed = TOTAL_SAMPLES

    if len(similar_pool) < max_similar_needed:
        print("Error: The similar pool does not contain enough samples.")
        return

    if len(dissimilar_pool) < max_dissimilar_needed:
        print(
            f"Error: The dissimilar pool contains only "
            f"{len(dissimilar_pool)} samples and cannot support "
            f"a sample size of {TOTAL_SAMPLES}."
        )
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    for ratio in ratios:
        num_similar = int(TOTAL_SAMPLES * ratio)
        num_dissimilar = TOTAL_SAMPLES - num_similar

        sampled_similar = random.sample(similar_pool, num_similar)
        sampled_dissimilar = random.sample(
            dissimilar_pool,
            num_dissimilar
        )

        final_list = sampled_similar + sampled_dissimilar
        random.shuffle(final_list)

        filename = f"train_sim_{int(ratio * 100)}pct.txt"
        filepath = os.path.join(OUTPUT_DIR, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            for pdb in final_list:
                f.write(f"{pdb}\n")

        print(
            f"Generated {filename:<20} | "
            f"Similar: {num_similar:<4} | "
            f"Dissimilar: {num_dissimilar:<4}"
        )

    print("\n" + "=" * 60)
    print(
        f"Six controlled training lists have been saved to:\n"
        f"{OUTPUT_DIR}"
    )
    print("=" * 60)


if __name__ == '__main__':
    random.seed(42)
    create_similarity_splits()