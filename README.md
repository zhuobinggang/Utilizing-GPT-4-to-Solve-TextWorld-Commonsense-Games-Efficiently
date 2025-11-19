## Usage

Use `python3` into the interactive mode, then use `from all_in_one import *` to load the source file.

Then:

```py
def run_example():
    # NOTE: Run this in interactive mode
    # NOTE: Before running this, make sure to set your OpenAI API key in environment variable OPENAI_API_KEY
    game_idx = 0
    env = get_game_env_new(2, game_idx)
    caller = GPT_Caller(env, zero_shot = False, gpt_type = 'gpt-4o-2024-05-13', cot = True, one_shot_easy = False, no_augment = False)
    caller.step(None) # first step: reset the game and get first response from GPT
    # NOTE: copy the command from GPT's response and paste into the next line script
    caller.step('put wet white jumper on clothesline')
    # NOTE: repeat the above two lines until the game ends 
```

## Package Version


```
textworld 1.6.1
openai 1.19.0
```
