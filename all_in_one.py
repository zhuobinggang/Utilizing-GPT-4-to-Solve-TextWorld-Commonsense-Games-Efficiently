# all code in one file
from textworld import EnvInfos
from openai import OpenAI
client = OpenAI() # TODO: set your api key in environment variable OPENAI_API_KEY
import pyperclip

infos_to_request = EnvInfos(description=True, inventory=True,
                               admissible_commands=True, objective=True,
                               verbs=True, command_templates=True,
                               entities=True, max_score=True, won=True,
                               moves = True, score=True,
                               lost=True, extras=["recipe", "walkthrough"])


# game loading utility

LEVELS = ['easy', 'medium', 'hard']
DATASET_NAMES = ['train', 'test', 'valid']
def get_game_name(level_index = 0, game_index = 0, dataset_index = 1):
    import glob
    level_name = LEVELS[level_index]
    dataset_name = DATASET_NAMES[dataset_index]
    GAME_NAMES = glob.glob(f'twc/{level_name}/{dataset_name}/*ulx')
    game_name = GAME_NAMES[game_index]
    print(game_name)
    return game_name

def get_game_env_by_path(game_path, need_reset = True):
    from games import dataset
    env, game_file_names = dataset.get_game_env(game_path, infos_to_request, max_episode_steps = 50, mode = 'test')
    if need_reset:
        obs, infos = env.reset()
    return env

# dataset_index: 0-train, 1-test, 2-valid
def get_game_env_new(level_index = 0, game_index = 0, dataset_index = 1):
    game_path = get_game_name(level_index, game_index, dataset_index)
    env = get_game_env_by_path(game_path)
    return Game(env, meta_info = f'LEVEL_{LEVELS[level_index]}_DATASET_{DATASET_NAMES[dataset_index]}_GAMEIDX_{game_index}')


class Game:
    def __init__(self, env, meta_info = ''):
        self.env = env
        self.obs, self.info = None, None
        self.reward, self.done = 0, False
        # history
        self.action_obs_pairs = []
        self.meta_info = meta_info
    def reset(self):
        self.obs, self.info = self.env.reset()
        self.obs = self.obs[0]
        return self.obs, self.info
    def act(self, action):
        a, b, c, d = self.env.step([action])
        self.obs, self.reward, self.done, self.info = a[0], b[0], c[0], d
        self.obs_clean()
        print(self.obs)
        self.action_obs_pairs.append((action, self.obs))
        return self.obs, self.reward, self.done, self.info
    def get_admissible_commands(self):
        return self.info['admissible_commands'][0]
    def get_inventory(self):
        return self.info['inventory'][0].strip().replace('\n','')
    def get_environment_desc(self):
        environment = self.info['description']
        environment = environment[0].strip().replace('\n','')
        return environment
    def get_reward(self):
        return self.info['score'][0]
    def obs_clean(self):
        obs = self.obs.strip().replace('\n','')
        info = self.info
        environment = self.get_environment_desc()
        # if obs the same as enviroment, trim it
        if obs == environment:
            obs = obs.split('.')[0] + '.'
        self.obs = obs
    def end(self):
        return self.info['won'][0] or self.info['lost'][0]


#######################################################################################
## Calling GPT to play the game
#######################################################################################



ONE_SHOT_EXP_AUGMENT = """Action 0: insert dirty yellow dress into washing machine -> You put the dirty yellow dress into the washing machine.Your score has just gone up by one point.Right position. Action 1: take dirty yellow T-shirt from bench -> You take the dirty yellow T-shirt from the bench. Action 2: insert dirty yellow T-shirt into washing machine -> You put the dirty yellow T-shirt into the washing machine.Your score has just gone up by one point.Right position. Action 3: take wet azure dress from suspended shelf -> You take the wet azure dress from the suspended shelf. Action 4: insert wet azure dress into clothes drier -> You put the wet azure dress into the clothes drier.Your score has just gone up by one point.Right position. Action 5: take white cap from bench -> You take the white cap from the bench. Action 6: go east -> -= Corridor =-You've entered a corridor. Action 7: put white cap on hat rack -> You put the white cap on the hat rack.Your score has just gone up by one point.Right position. Action 8: take dirty cardigan -> You pick up the dirty cardigan from the ground. Action 9: take dirty checkered shirt from shoe cabinet -> You take the dirty checkered shirt from the shoe cabinet. Action 10: take dirty maroon dress -> You pick up the dirty maroon dress from the ground. Action 11: go west -> -= Laundry Room =-You've entered a laundry room. Action 12: insert dirty cardigan into washing machine -> You put the dirty cardigan into the washing machine.Your score has just gone up by one point.Right position. Action 13: insert dirty checkered shirt into washing machine -> You put the dirty checkered shirt into the washing machine.Your score has just gone up by one point.Right position. Action 14: insert dirty maroon dress into washing machine -> You put the dirty maroon dress into the washing machine.Your score has just gone up by one point.Right position."""


ONE_SHOT_EXP_NO_AUG = """Action 0: insert dirty yellow dress into washing machine -> You put the dirty yellow dress into the washing machine.Your score has just gone up by one point. Action 1: take dirty yellow T-shirt from bench -> You take the dirty yellow T-shirt from the bench. Action 2: insert dirty yellow T-shirt into washing machine -> You put the dirty yellow T-shirt into the washing machine.Your score has just gone up by one point. Action 3: take wet azure dress from suspended shelf -> You take the wet azure dress from the suspended shelf. Action 4: insert wet azure dress into clothes drier -> You put the wet azure dress into the clothes drier.Your score has just gone up by one point. Action 5: take white cap from bench -> You take the white cap from the bench. Action 6: go east -> -= Corridor =-You've entered a corridor. Action 7: put white cap on hat rack -> You put the white cap on the hat rack.Your score has just gone up by one point. Action 8: take dirty cardigan -> You pick up the dirty cardigan from the ground. Action 9: take dirty checkered shirt from shoe cabinet -> You take the dirty checkered shirt from the shoe cabinet. Action 10: take dirty maroon dress -> You pick up the dirty maroon dress from the ground. Action 11: go west -> -= Laundry Room =-You've entered a laundry room. Action 12: insert dirty cardigan into washing machine -> You put the dirty cardigan into the washing machine.Your score has just gone up by one point. Action 13: insert dirty checkered shirt into washing machine -> You put the dirty checkered shirt into the washing machine.Your score has just gone up by one point. Action 14: insert dirty maroon dress into washing machine -> You put the dirty maroon dress into the washing machine.Your score has just gone up by one point."""

ONE_SHOT_EXP_AUGMENT_SIMPLE = """Action 0: take dirty gray underpants from work table -> You take the dirty gray underpants from the work table. Action 1: insert dirty gray underpants into washing machine -> You put the dirty gray underpants into the washing machine.Your score has just gone up by one point.Right position."""


ONE_SHOT_EXP_SIMPLE_NO_AUG = """Action 0: take dirty gray underpants from work table -> You take the dirty gray underpants from the work table. Action 1: insert dirty gray underpants into washing machine -> You put the dirty gray underpants into the washing machine.Your score has just gone up by one point."""

QUESTION_TEMPLATE_NO_COT = """Question: To put things in there proper locations and improve your score, what should you do? Choose 'one' action from above list.
Next action: <fill in>"""

QUESTION_TEMPLATE = """Question: To put things in there proper locations and improve your score, what should you do? Think step by step then choose 'one' action from above list.
Consideration: <fill in>
Next action: <fill in>"""

TASK = 'You are a experienced text game player, your goal is put things in there proper locations and improve your score.'
QUESTION = "To put things in there proper locations and improve your score, what should you do? Think step by step then choose 'one' action from above list."
QUESTION_NO_COT = "To put things in there proper locations and improve your score, what should you do? Choose 'one' action from above list."
FILL_IN_TEMPLATE = '<fill in>'

########################
GPT4 = 'gpt-4-1106-preview'
GPT35 = 'gpt-3.5-turbo-0613'
GPT4o = 'gpt-4o-2024-05-13'
GPT4o_mini = 'gpt-4o-mini-2024-07-18'


##################### 2024.11.13

TASK_NEW = 'You are a text game player, your goal is to put things in their proper locations and improve your score. You can only perform one action at a time. Answer in json form: {"consideration": string, "action": string}.'
TASK_FINETUNE = 'You are a text game player, your goal is to put things in their proper locations and improve your score. You can only perform one action at a time.'
TASK_COT_DISTLL = 'You are a text game player, your goal is to put things in their proper locations and improve your score. You can only perform one action at a time. You have already taken the best action based on the current situation. Now, you need to explain the reasons behind your choice.'

TASK_FTWP = 'Your task is to find and examine the recipe, then prepare the ingredients as required, prepare the meal and eat it.'


class Prompt_builder:
    def __init__(self, task = TASK, action_history = None, inventory = None, current_enviroment = None, example = None,  action_list = None, question = QUESTION, consideration = FILL_IN_TEMPLATE, next_action = FILL_IN_TEMPLATE, another_room_info = None):
        self.task = task
        self.action_history = action_history
        self.inventory = inventory
        self.current_enviroment = current_enviroment
        self.example = example
        self.action_history = action_history
        self.action_list = action_list
        self.question = question
        self.consideration = consideration
        self.next_action = next_action
        self.another_room_info = another_room_info
        self.system_msg = ''
        self.user_msg = ''
        self.prompt = ''
    def build(self):
        system_msg = ''
        system_msg += f'Task: {self.task}\n' if self.task else ''
        system_msg += f'Example walkthrough: {self.example}\n' if self.example else ''
        system_msg += f'Action history: {self.action_history}\n' if self.action_history else ''
        system_msg += f'Inventory: {self.inventory}\n' if self.inventory else ''
        system_msg += f'Another room: {self.another_room_info}\n' if self.another_room_info else ''
        system_msg += f'Current enviroment: {self.current_enviroment}\n' if self.current_enviroment else ''
        system_msg = system_msg.strip()
        self.system_msg = system_msg
        user_msg = ''
        user_msg += f'Action you can take:\n{self.action_list}\n' if self.action_list else ''
        user_msg += f'Question: {self.question}\n' if self.question else ''
        user_msg += f'Consideration: {self.consideration}\n' if self.consideration else ''
        user_msg += f'Next action: {self.next_action}\n' if self.next_action else ''
        user_msg = user_msg.strip()
        self.user_msg = user_msg
        self.prompt = f'{system_msg}\n{user_msg}'


def get_system_user_msg_builder(current_enviroment, inventory, available_actions, action_obs_pairs = [], zero_shot = True, cot = True, one_shot_easy = False, no_augment = False):
    builder = Prompt_builder()
    builder.inventory = inventory
    builder.current_enviroment = current_enviroment
    available_action_text = ''
    for act in available_actions:
        available_action_text += f'* {act}\n'
    builder.action_list = available_action_text
    action_history = ''
    if len(action_obs_pairs) > 0:
        for idx, (act, obs) in enumerate(action_obs_pairs):
            action_history += f'Action {idx}: {act} -> {obs} '
    else:
        action_history = 'No action was taken now.'
    builder.action_history = action_history
    if zero_shot:
        builder.example = None
    else: # one shot
        if one_shot_easy and no_augment:
            builder.example = ONE_SHOT_EXP_SIMPLE_NO_AUG
        elif one_shot_easy and not no_augment:
            builder.example = ONE_SHOT_EXP_AUGMENT_SIMPLE
        elif not one_shot_easy and no_augment:
            builder.example = ONE_SHOT_EXP_NO_AUG
        elif not one_shot_easy and not no_augment: # 提案手法
            builder.example = ONE_SHOT_EXP_AUGMENT
    if cot:
        builder.question = QUESTION
    else:
        builder.question = QUESTION_NO_COT
        builder.consideration = None
    return builder

def get_system_user_msg_v2(current_enviroment, inventory, available_actions, action_obs_pairs = [], zero_shot = True, cot = True, one_shot_easy = False, no_augment = False):
    builder = get_system_user_msg_builder(current_enviroment, inventory, available_actions, action_obs_pairs, zero_shot, cot, one_shot_easy, no_augment)
    builder.build()
    return builder.system_msg, builder.user_msg



def quest_gpt(system_msg, user_msg, gpt_type):
    completion, dic = quest_gpt_raw(system_msg, user_msg, gpt_type)
    return completion

def quest_gpt_raw(system_msg, user_msg, gpt_type):
    completion = client.chat.completions.create(
      model=gpt_type, # 
      messages=[
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
      ],
      temperature = 0
    )
    # To clipboard
    content = completion.choices[0].message.content
    usage = str(completion.usage)
    print(content)
    print(usage)
    # To clipboard
    copied = False
    for line in content.split('\n'):
        line = line.lower()
        if line.startswith('next action:'):
            text_to_paste = line.replace('next action:', '').strip()
            pyperclip.copy(f"c('{text_to_paste}')")
            print(f'COMMAND GOT: {text_to_paste}')
            copied = True
    if not copied:
        pyperclip.copy('')
        print(f'BE CAREFULL!')
    dic = {'response': content, 'usage': usage}
    return completion, dic


class GPT_Caller:
    def __init__(self, env: Game, zero_shot = True, gpt_type = 'gpt-3.5-turbo-0613',  cot = True, one_shot_easy = False, no_augment = False, step_limit = 20):
        self.zero_shot = zero_shot
        self.gpt_type = gpt_type
        self.env = env
        self.cot =cot 
        self.one_shot_easy = one_shot_easy
        self.no_augment = no_augment
        self.step_limit = step_limit 
        self.filename = f'ZERO_SHOT_{zero_shot}_COT_{cot}_GPT_{gpt_type}_ONE_SHOT_EASY_{one_shot_easy}_NO_AUGMENT_{no_augment}_STEP_LIMIT_{step_limit}_{env.meta_info}.pkl' 
        print(self.filename)
        self.step_counter = 0
        # history
        self.system_user_msgs = []
        self.gpt_responses = []
    def __call__(self, description, inventory, available_actions, action_obs_pairs):
        system_msg, user_msg = get_system_user_msg_v2(description, inventory, available_actions, action_obs_pairs, zero_shot = self.zero_shot, cot = self.cot, one_shot_easy = self.one_shot_easy, no_augment = self.no_augment)
        dd = quest_gpt(system_msg, user_msg, gpt_type = self.gpt_type)
        if self.env is not None:
            self.system_user_msgs.append(system_msg + user_msg)
            self.gpt_responses.append(dd)
        return dd
    def step(self, command):
        if self.step_counter < self.step_limit:
            self.step_counter += 1
            if command is None:
                self.env.reset()
            else:
                self.env.act(command)
            description = self.env.get_environment_desc()
            inventory = self.env.get_inventory()
            available_actions = self.env.get_admissible_commands()
            action_obs_pairs = self.env.action_obs_pairs
            if self.env.end():
                print('Game Ended')
                self.save()
            else:
                _ = self.__call__(description, inventory, available_actions, action_obs_pairs)
        else:
            print(f'NO MORE ACTION CAN TAKE, STEP_COUNTER NOW: {self.step_counter}')
            self.save()
    def save(self):
        filename = 'exp/auto_filename/' + self.filename
        dic = {'system_user_msgs': self.system_user_msgs, 'gpt_responses': self.gpt_responses}
        import pickle
        with open(filename, 'wb') as handle:
            pickle.dump(dic, handle, protocol=pickle.HIGHEST_PROTOCOL)



###########################################################################
# Usage example
###########################################################################


# NOTE: Use this for testing GPT to be setting well
def quest_test(system_msg = 'You are a helpful assistant.', user_msg = 'Tell me a joker.', gpt3 = False):
    if gpt3:
        model="gpt-3.5-turbo"
    else:
        # model = "gpt-4-1106-preview"
        model = "gpt-4-0125-preview"
    return quest_gpt(system_msg, user_msg, model)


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