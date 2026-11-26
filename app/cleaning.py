from app.data_utils import clean_dataset

if __name__ == "__main__":
    data, report = clean_dataset()
    print("Cleaning completed.")
    print(f"Rows after cleaning: {len(data):,}")
    print("Cleaning report:")
    for key, value in report.items():
        print(f"- {key}: {value}")
