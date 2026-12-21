from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


def main():

    info = """
    Elon Reeve Musk was born on June 28, 1971, in Pretoria, South Africa.
    He moved to Canada in 1989 and attended Queen's University in Ontario
    before transferring to the University of Pennsylvania, where he earned
    bachelor's degrees in physics and economics.

    In 1995, Musk co-founded Zip2 with his brother Kimbal. The company built
    online city guides with maps and business listings for newspapers. After
    Compaq acquired Zip2 in 1999, Musk co-founded the online financial services
    company X.com. It merged with Confinity in 2000, and the combined business
    took the name PayPal in 2001. eBay bought PayPal in 2002.

    Musk founded SpaceX in 2002 to develop lower-cost launch vehicles. Its
    Falcon 1 reached orbit in 2008 after three failed launch attempts. In
    2012, a SpaceX Dragon became the first commercial spacecraft to reach the
    International Space Station. The company landed a Falcon 9 first stage
    in 2015, and the first Falcon Heavy launch in 2018 carried Musk's personal
    Tesla Roadster as a test payload.

    Musk invested in Tesla in 2004 and became its CEO in 2008. Tesla began
    delivering its electric Roadster in 2008 and introduced the Model S sedan
    in 2012. Musk co-founded OpenAI in 2015 and Neuralink, a company developing
    brain-computer interfaces, in 2016. He bought Twitter in 2022 and renamed
    the service X in 2023.
    """

    summary_tpl = """
    given an information {info} about the person I want you to create
    1. A short summary
    2. Two interesting facts about them
    """

    summary_prompt_tpl = PromptTemplate(input_variables=["info"], template=summary_tpl)
    llm = ChatOpenAI(model="gpt-6-luna")
    # llm = ChatOllama(model="qwen4:35b-a3b-q4_K_M")
    chain_local = summary_prompt_tpl | llm
    resp = chain_local.invoke({"info": info})

    print(resp.text)

    # print(resp.response_metadata["token_usage"])
    # print(resp.response_metadata["finish_reason"])


if __name__ == "__main__":
    main()
