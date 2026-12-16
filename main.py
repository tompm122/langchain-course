from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

_ = load_dotenv()


def main():
    print("Hello from langchain-course!")
    topic = """
    The cat (Felis catus), also called domestic cat and house cat, is a small domesticated carnivorous mammal. A member of the family Felidae, it is an obligate carnivore and adept at killing small prey species such as mice and rats with its retractable claws. It has a strong, flexible body, quick reflexes, and sharp teeth. Its night vision and sense of smell are well developed. It is a social species, but a solitary hunter and a crepuscular predator. Cat communication includes meowing, purring, trilling, hissing, growling, grunting, body language, and scent marking. It can hear sounds too faint or too high in frequency for human ears, such as those made by small mammals. It secretes and perceives pheromones. Cat intelligence is evident in its ability to adapt, learn through observation, and solve problems.

    Advances in archaeology and genetics have shown that the domestication of the cat started in the Near East around 7500 BCE. Today, the domestic cat occurs across the globe and is valued by humans for companionship and its ability to kill vermin. It is commonly kept as a pet, working cat, and pedigreed cat shown at cat fancy events. Out of the estimated 600 million domestic cats worldwide, 400 million reside in Asia, including 58 million in China. About 73.8 million cats are estimated to live in the United States, and about 10.9 million cats in the United Kingdom. The cat also ranges freely as a feral cat, avoiding human contact. Pet abandonment contributes to increasing of the global feral cat population, which has driven the decline of bird, mammal, and reptile species. Population control includes spaying and neutering.
    """

    summary_template = """
    given the information {topic} about the topic I want you to create:
    1. A short summary
    2. two interesting facts about it
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["topic"], template=summary_template
    )


    llm = ChatOllama(
    model="gemma3:4b",
    temperature=0,
    reasoning=False,
)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"topic": topic})
    print(response.content)
    print(response.response_metadata)



if __name__ == "__main__":
    main()
