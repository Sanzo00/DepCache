import argparse
from typing import List, Tuple

from utils import read_json

fmt = "\n=== {:30} ===\n"
from falkor import Falkor


def check_triplets(triplets: List[Tuple[str, str, str]]):
    print(f"Total number of triplets: {len(triplets)}")
    count_repeat = 0
    count_format_error = 0
    seen = set()
    for triplet in triplets:
        if len(triplet) == 3:
            t = tuple(triplet)
            if t in seen:
                count_repeat += 1
                print(f"Duplicate skipped: {t}")
                continue
            seen.add(t)
        else:
            count_format_error += 1
            print(f"Format error skipped: {triplet}")

    print(f"Number of duplicate triplets: {count_repeat}")
    print(f"Number of format error triplets: {count_format_error}")


def find_format_conflict_pairs(
    triplets: List[Tuple[str, str, str]],
) -> List[Tuple[Tuple[str, str, str], Tuple[str, str, str]]]:

    conflict_pairs = []
    seen_pairs = set()

    n = len(triplets)
    for i in range(n):
        t1 = triplets[i]
        subj1, rel1, obj1 = t1
        fmt1 = rel1.replace(" ", "_").upper()
        fmt_t1 = (subj1, fmt1, obj1)

        for j in range(i + 1, n):
            t2 = triplets[j]
            subj2, rel2, obj2 = t2
            fmt2 = rel2.replace(" ", "_").upper()
            fmt_t2 = (subj2, fmt2, obj2)

            if fmt_t1 == fmt_t2 and t1 != t2:
                pair_key = tuple(sorted([id(t1), id(t2)]))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    conflict_pairs.append((t1, t2))

    print(f"\nDetected format-conflicting triplet pairs: {len(conflict_pairs)}")
    for i, (t1, t2) in enumerate(conflict_pairs, 1):
        print(f"Conflict pair #{i}:")
        print(f"  Triplet 1: {t1}")
        print(f"  Triplet 2: {t2}")
    return conflict_pairs


def find_missing_triplets(
    original_triplets: List[Tuple[str, str, str]],
    retrieved_triplets: List[Tuple[str, str, str]],
) -> List[Tuple[str, str, str]]:

    # Original and retrieved triplet sets
    original_set = set(tuple(t) for t in original_triplets if len(t) == 3)
    retrieved_set = set(tuple(t) for t in retrieved_triplets if len(t) == 3)

    # Format original triplets
    formatted_triplets = []
    for triplet in original_triplets:
        if len(triplet) == 3:
            subj, rel, obj = triplet
            rel_formatted = rel.replace(" ", "_").upper()
            formatted_triplet = (subj, rel_formatted, obj)
            formatted_triplets.append(formatted_triplet)

    formatted_set = set(formatted_triplets)

    print("Number of original triplets:", len(original_set))
    print("Number of formatted original triplets:", len(formatted_set))
    print("Number of triplets retrieved from DB:", len(retrieved_set))

    if len(original_set) != len(formatted_set):
        print("Warning: Mismatch between original and formatted triplet counts!")
        format_conflict_pairs = find_format_conflict_pairs(original_triplets)

    missing = formatted_set - retrieved_set
    print(f"Number of missing triplets: {len(missing)}")
    print(f"Examples of missing triplets: {list(missing)[:10]}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Triplet processing and insertion.")
    parser.add_argument("--dataset", type=str, default="dragonball")
    parser.add_argument("--db", type=str, default="test3")
    args = parser.parse_args()

    db = Falkor(args.db)

    triplets_path = (
        f"/home/yangxb/DepCache/experiment/falkordb/data/{args.dataset}_triplets.json"
    )
    triplets = read_json(triplets_path)

    # Check for duplicate or malformed triplets
    check_triplets(triplets)

    user_input = (
        input(
            "Insert triplets into the graph? (Enter 'y' to confirm, anything else to skip): "
        )
        .strip()
        .lower()
    )
    if user_input == "y":
        for triplet in triplets:
            if len(triplet) == 3:
                db.upsert_triplet(triplet)
                print(f"Inserted: {triplet}")
            else:
                print(f"Skipped invalid triplet: {triplet}")
    else:
        print("Triplet insertion skipped.")

    retrieved_triplets = db.get_triplets()
    # Check for missing triplets
    find_missing_triplets(triplets, retrieved_triplets)
