import json


TRAINING_SAMPLES = {
    "setosa": [
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
    ],
    "versicolor": [
        [7.0, 3.2, 4.7, 1.4],
        [6.4, 3.2, 4.5, 1.5],
        [6.9, 3.1, 4.9, 1.5],
    ],
    "virginica": [
        [6.3, 3.3, 6.0, 2.5],
        [5.8, 2.7, 5.1, 1.9],
        [7.1, 3.0, 5.9, 2.1],
    ],
}


def train() -> None:
    centroids = {}
    for class_name, samples in TRAINING_SAMPLES.items():
        centroids[class_name] = [
            sum(sample[index] for sample in samples) / len(samples)
            for index in range(4)
        ]

    with open("iris_model.json", "w", encoding="utf-8") as model_file:
        json.dump({"centroids": centroids}, model_file)

    print("Trained nearest-centroid model with 4 iris features.")
    print(f"Classes: {list(centroids)}")


if __name__ == "__main__":
    train()
