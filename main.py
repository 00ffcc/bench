import asyncio
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm.asyncio import tqdm
from openai import AsyncOpenAI
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv
_ = load_dotenv()

# --- 1. Configuration ---
# Define all models to be benchmarked here.
# Each model is a dictionary containing its 'name', 'api_key', and 'base_url'.
# The 'name' is a unique identifier you choose.
# For official OpenAI models, use 'base_url': "https://api.openai.com/v1".

MODEL_CONFIGS = [
    {
        "name": "Pro/deepseek-ai/DeepSeek-R1",
        "api_key": os.getenv("SILICONFLOW_API_KEY"), # <-- Replace with your API Key
        "base_url": "https://api.siliconflow.cn/v1/chat/completions",
    },
    {
        "name": "Pro/deepseek-ai/DeepSeek-V3",
        "api_key": os.getenv("SILICONFLOW_API_KEY"),
        "base_url": "https://api.siliconflow.cn/v1/chat/completions",
    },
    {
        "name": "Qwen/Qwen3-235B-A22B-Thinking-2507",
        "api_key": os.getenv("SILICONFLOW_API_KEY"),
        "base_url": "https://api.siliconflow.cn/v1/chat/completions",
    },
    {
        "name": "Mind_Link_beta_72B",
        "api_key": "nc6Dt7DrLJNzLELiqOR1bogO5Oh1qHtO", # mindlink public API key
        "base_url": "https://sd2690u280c6ft26qcdi0.apigateway-cn-beijing.volceapi.com/v1/chat/completions",
    },
    {
        "name": "gemini-2.5-pro",
        "api_key": os.getenv("GEMINI_API_KEY"),
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
    {
        "name": "gemini-2.5-flash",
        "api_key": os.getenv("GEMINI_API_KEY"),
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
]


# --- 2. Core API Call Function ---

async def call_llm_json_output(
    client: AsyncOpenAI, model_name: str, system_prompt: str, user_prompt: str
) -> Optional[Dict[str, Any]]:
    """
    Calls an LLM API expecting a JSON output using a specific client.

    Returns:
        A parsed JSON dictionary, or None on failure.
    """
    try:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"ERROR: API call or JSON parsing failed for model {model_name}: {e}")
        return None

# --- 3. Task Stage Definitions ---

async def generate_problem(model_name: str, client: AsyncOpenAI) -> Optional[Dict[str, Any]]:
    """Stage 1: A model generates a difficult math problem."""
    system_prompt = """
    You are a world-class mathematician and problem-setter.
    Your task is to create a very difficult, university-level mathematics problem.
    Your output MUST be a single JSON object with three keys:
    1. "question": A string containing the full problem description.
    2. "solution_process": A string with a detailed, step-by-step solution.
    3. "answer": A string or number providing the clear, unambiguous final answer.
    Do not include any text outside the JSON object.
    """
    user_prompt = "Please generate a difficult math problem that adheres to the required JSON format."
    problem_data = await call_llm_json_output(client, model_name, system_prompt, user_prompt)
    if problem_data and all(k in problem_data for k in ['question', 'solution_process', 'answer']):
        problem_data['generator'] = model_name
        return problem_data
    return None

async def validate_problem(validator_name: str, client: AsyncOpenAI, problem_to_validate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Stage 2: A model reviews a problem, solution, and answer for correctness."""
    system_prompt = """
    You are a meticulous mathematics professor performing a peer review.
    You will receive a JSON object containing a "question", "solution_process", and "answer".
    Your task is to determine if the solution process correctly solves the question and if the answer is accurate based on that process.
    Your output MUST be a single JSON object with exactly two keys:
    1. "reasoning": A brief string explaining your validation decision.
    2. "is_valid": A boolean (true or false).
    Do not include any text outside the JSON object.
    """
    # We remove the generator's name before sending for validation
    problem_for_validator = {k: v for k, v in problem_to_validate.items() if k != 'generator'}
    user_prompt = json.dumps(problem_for_validator, ensure_ascii=False)
    return await call_llm_json_output(client, validator_name, system_prompt, user_prompt)

async def solve_problem(solver_name: str, client: AsyncOpenAI, question: str) -> Optional[Dict[str, Any]]:
    """Stage 3: A model solves a given problem."""
    system_prompt = """
    You are a top-tier mathematical problem solver.
    You will be given a math problem to solve.
    Your output MUST be a single JSON object with exactly two keys:
    1. "solution_process": A string detailing your step-by-step thinking to reach the solution.
    2. "final_answer": A string or number for the final, simplified answer.
    Do not include any extra explanatory text outside the JSON object.
    """
    user_prompt = f"The problem is: {question}"
    return await call_llm_json_output(client, solver_name, system_prompt, user_prompt)


# --- 4. Main Orchestration Logic ---

async def main():
    """Main function to orchestrate the entire benchmark tournament."""
    model_names = [m['name'] for m in MODEL_CONFIGS]
    n = len(model_names)
    
    print(f"--- Model Benchmark Tournament Starting: {n} models competing ---")
    for cfg in MODEL_CONFIGS:
        print(f"  - Model: {cfg['name']}, Endpoint: {cfg['base_url']}")

    clients = {
        cfg['name']: AsyncOpenAI(api_key=cfg['api_key'], base_url=cfg['base_url'])
        for cfg in MODEL_CONFIGS
    }

    # === Stage 1: Problem Generation ===
    print(f"\n--- Stage 1: {n} models concurrently generating problems... ---")
    generation_tasks = [generate_problem(name, clients[name]) for name in model_names]
    generated_problems = await tqdm.gather(*generation_tasks, desc="Generating Problems")
    generated_problems = [p for p in generated_problems if p is not None]
    print(f"Successfully generated {len(generated_problems)} problems.")

    # === Stage 2: Peer Review / Validation ===
    print(f"\n--- Stage 2: Cross-validating problems... ---")
    validated_problems = []
    for prob in tqdm(generated_problems, desc="Validating Problems"):
        generator_model = prob['generator']
        validators = [name for name in model_names if name != generator_model]
        validation_tasks = [validate_problem(v_name, clients[v_name], prob) for v_name in validators]
        results = await asyncio.gather(*validation_tasks)
        
        valid_votes = [res.get('is_valid', False) for res in results if res]
        
        # Majority vote (more than half of validators must agree)
        if sum(valid_votes) > len(validators) / 2:
            validated_problems.append(prob)
            print(f"✅ Problem from {generator_model} was VALIDATED.")
        else:
            print(f"❌ Problem from {generator_model} was REJECTED.")
            # Optional: Print reasoning for rejection
            for validator_name, res in zip(validators, results):
                if res:
                    print(f"  - Validator {validator_name}: {res.get('is_valid')}. Reason: {res.get('reasoning')}")

    if not validated_problems:
        print("\nNo problems passed validation. Halting benchmark.")
        return

    print(f"\n--- {len(validated_problems)} problems proceed to the solving stage. ---")

    # === Stage 3: Problem Solving Competition ===
    print(f"\n--- Stage 3: Models solving validated problems... ---")
    win_matrix = pd.DataFrame(0, index=model_names, columns=model_names)
    games_played = pd.DataFrame(0, index=model_names, columns=model_names)

    for prob in tqdm(validated_problems, desc="Solving Competition"):
        generator_model = prob['generator']
        question = prob['question']
        correct_answer = str(prob['answer']).strip()

        solvers = [name for name in model_names if name != generator_model]
        solve_tasks = [solve_problem(s_name, clients[s_name], question) for s_name in solvers]
        solver_results = await asyncio.gather(*solve_tasks)

        for solver_model, result in zip(solvers, solver_results):
            games_played.loc[solver_model, generator_model] += 1
            
            solver_answer = str(result.get('final_answer')).strip() if result and 'final_answer' in result else None

            if solver_answer and solver_answer == correct_answer:
                win_matrix.loc[solver_model, generator_model] += 1
                print(f"✅ Correct: {solver_model} solved {generator_model}'s problem.")
            else:
                print(f"❌ Incorrect: {solver_model} failed to solve {generator_model}'s problem.")
                print(f"      Expected Answer: '{correct_answer}'")
                print(f"      Solver's Answer:   '{solver_answer}'")
                if result and 'solution_process' in result:
                    print(f"      Solver's Process: {result.get('solution_process')[:150]}...") # Print snippet

    # === Stage 4: Results Calculation and Visualization ===
    print("\n--- Stage 4: Calculating win rates and generating heatmap ---")
    
    # Avoid division by zero
    win_rate_matrix = win_matrix.div(games_played).fillna(0)

    print("\n--- Win Rate Matrix ---")
    print("Rows (Solvers) vs. Columns (Generators)")
    print(win_rate_matrix.to_string(formatters={'_': '{:.2%}'.format}))

    # Plotting the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        win_rate_matrix,
        annot=True,
        fmt=".2%",
        cmap="viridis",
        linewidths=.5,
        cbar_kws={'label': 'Win Rate'}
    )
    plt.title('Model Performance Benchmark: Win Rate Heatmap', fontsize=16)
    plt.xlabel('Problem Generator Model', fontsize=12)
    plt.ylabel('Problem Solver Model', fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    output_filename = "model_performance_heatmap_with_reasoning.png"
    plt.savefig(output_filename)
    print(f"\nHeatmap saved to {output_filename}")
    plt.show()

    # Gracefully close all client sessions
    await asyncio.gather(*(client.close() for client in clients.values()))

if __name__ == "__main__":
    asyncio.run(main())
