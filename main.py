from dotenv import load_dotenv

load_dotenv()


def main():
    print("Hello from ice-breaker!")
    print(os.getenv("OPENAI_API_KEY"))


if __name__ == "__main__":
    main()
