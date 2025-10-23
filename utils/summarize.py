import textwrap
import pandas as pd
import os

def template_summary(top_df: pd.DataFrame, base: dict, client_name="Adobe"):
    top = top_df.head(3).to_dict(orient="records")
    lines = [f"{client_name} Cloud Sustainability – Scenario Summary",
             f"Baseline: Cost ${base['cost_usd']:.0f}, CO₂ {base['co2_kg']:.1f} kg."]
    for i, r in enumerate(top, 1):
        lines.append(
          f"{i}) Move {r['pct_shift']}% of {r['workload']} from {r['src']} → {r['tgt']}: "
          f"CO₂ {r['co2_delta_pct']:.1f}% , Cost {r['cost_delta_pct']:.1f}% (score {r['score']:.1f})."
        )
    rec = "Recommendation: Prioritize scenario 1 for next cycle; monitor cost impact and validate SLOs."
    lines.append(rec)
    return "\n".join(lines)

# Optional: OpenAI summary
def llm_summary_openai(top_df: pd.DataFrame, base: dict, client_name="Adobe"):
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        bullet = top_df.head(3).to_dict(orient="records")
        prompt = f"""
Act as a cloud sustainability advisor. Given this baseline and scenarios, write a concise executive summary (120-180 words) for {client_name}'s CFO and Sustainability Officer. 
Baseline: {base}. 
Top scenarios: {bullet}. 
Explain the best trade-off and recommend next steps with quantified CO2 and cost deltas.
"""
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.2
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM disabled or error: {e}]\n\n" + template_summary(top_df, base, client_name)