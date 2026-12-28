def generate_weights():

    combinations = []

    for win in range(0, 101, 5):
        for offense in range(0, 101, 5):
            for defense in range(0, 101, 5):
                for diff in range(0, 101, 5):

                    if win + offense + defense + diff == 100:

                        combinations.append(
                            (win, offense, defense, diff)
                        )

    return combinations


weights = generate_weights()

print(f"Total combinations: {len(weights)}")