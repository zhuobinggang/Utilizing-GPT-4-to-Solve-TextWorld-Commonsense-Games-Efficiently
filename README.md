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

## Citation

```
@inproceedings{zhuo-murata-2024-utilizing,
    title = "Utilizing {GPT}-4 to Solve {T}ext{W}orld Commonsense Games Efficiently",
    author = "Zhuo, Binggang  and
      Murata, Masaki",
    editor = "Madge, Chris  and
      Chamberlain, Jon  and
      Fort, Karen  and
      Kruschwitz, Udo  and
      Lukin, Stephanie",
    booktitle = "Proceedings of the 10th Workshop on Games and Natural Language Processing @ LREC-COLING 2024",
    month = may,
    year = "2024",
    address = "Torino, Italia",
    publisher = "ELRA and ICCL",
    url = "https://aclanthology.org/2024.games-1.9/",
    pages = "76--84",
    abstract = "Most artificial intelligence agents in interactive fiction games are implemented using reinforcement learning. Considering the recent rapid development of large language models, we propose an approach that utilizes a large language model to tackle interactive fiction game tasks. The chosen test dataset is TextWorld Commonsense, an interactive fiction game environment designed for artificial intelligence agents. In these games, the AI agent{'}s task is to organize rooms and place items in appropriate locations. To achieve a high score in the game, common sense knowledge about ``which items belong to which locations'' is important. Our approach is based on GPT-4 and a carefully designed prompt. Experimental results demonstrate that our approach outperforms prior research. Specifically, GPT-4 with feedback-augmented prompt successfully completed all tasks in both simple and medium level game environments without fine-tuning. In hard level game environments, our approach achieved a normalized score of 0.70, surpassing the best baseline score of 0.57."
}
```
