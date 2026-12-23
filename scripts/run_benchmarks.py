from inference_portfolio.benchmark import write_results


if __name__ == "__main__":
    import json

    print(json.dumps(write_results(), indent=2))
