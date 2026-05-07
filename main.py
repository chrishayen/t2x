from config import Settings


def main():
    settings = Settings()
    print(f"OpenAI Base URL: {settings.openai_base_url}")


if __name__ == "__main__":
    main()
