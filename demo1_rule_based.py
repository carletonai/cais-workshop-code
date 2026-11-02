def predict_fruit(weight):
    if weight < 150:
        return "apple"
    return "orange"

def main():
    for weight in [135, 155, 185]:
        print(f"{weight}g -> {predict_fruit(weight)}")

if __name__ == "__main__":
    main()