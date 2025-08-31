from agents import Agent,Runner,AsyncOpenAI , OpenAIChatCompletionsModel , function_tool , handoffs
from agents.run import RunConfig 
import os
from dotenv import load_dotenv , find_dotenv
import random





load_dotenv(find_dotenv())
gemini_api_key = os.getenv("GEMINI_API_KEY")


@function_tool

def generate_event():
    """
    Returns a random story event string.
    
    Returns:
        str: A fantasy-themed event description.
    """
    events = [
        "You enter a dark cave filled with glowing mushrooms.",
        "A hidden chest lies beneath an ancient tree.",
        "You encounter a bridge guarded by a fire-breathing troll.",
        "You stumble into a trap — arrows shoot from the walls!",
        "A wandering merchant offers you a mysterious potion."
    ]
    return random.choice(events)

@function_tool
def roll_dice(sides=6):
    """
    Simulates rolling a dice with the given number of sides.
    
    Args:
        sides (int): Number of sides on the dice. Default is 6.
    
    Returns:
        int: A random integer between 1 and 'sides'.
    """
    return random.randint(1, sides)
provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider,

)

run_config = RunConfig(
    model = model,
    model_provider = provider,
    tracing_disabled = True,
)


NarratorAgent = Agent(
    name="Narrator Agent",
    instructions='''You are a helpful agent that generates fantasy-themed story events for the user. you will use generate_event tool
      to generate the story events.''',
    tools=[generate_event],
)


MonsterAgent = Agent(
    name="Monster Agent",
    instructions='''You are a helpful agent that generates random monster encounters for the user. you will use roll_dice tool
      to generate the monster encounters.The dice should have 6 sides''',
    tools=[roll_dice],
)
ItemAgent = Agent(
    name="Item Agent",
    instructions='''You are a helpfull agent that genrates a random reward from a inventory when a user select selects treasure box option.''',
    
)



print('''######################### Welcome to the Fantasy Adventure Gamme################################''')

print('''Choose one of the following options:
      1. Explore a cave
      2. Fight a monster
      3. Open a treasure box''')
user_choice = input("Enter your choice (1, 2, or 3): ")
if user_choice == "1":

    run = Runner.run_sync(
        starting_agent= NarratorAgent,
        run_config=run_config,
        input = user_choice
        
    )

elif user_choice == "2":
    run = Runner.run_sync(
        starting_agent= MonsterAgent,
        run_config=run_config,
        input = user_choice
        
    )
elif user_choice == "3":
    run = Runner.run_sync(
        starting_agent= ItemAgent,
        run_config=run_config,
        input = user_choice
        
    )
else:
    print("Invalid choice. Please select 1, 2, or 3.")
    exit()





print(run.final_output)
