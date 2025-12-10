alignment_prompt = """
#### Task

Perform **Entity Alignment** and **Relation Alignment** across all collections of triplets provided in the nested list. Ensure that identical entities and relationships are standardized consistently across the entire input, not just within individual collections.

- **Entity Alignment**: Identify and merge different expressions of the same entity. Ensure all variations of an entity are unified into a single, standardized name.
- **Relation Alignment**: Identify and merge different expressions of the same relationship. Ensure all variations of a relationship are unified into a single, standardized form.

**Input Format**:
The input is a nested list, where each sub-list is a collection of triplets. Each triplet follows this format:
`["Subject Entity", "Relation", "Object Entity"]`

Example **Input**:
[
    [
        ["International Business Machines Corporation",
            "headquartered_in", "New York"],
        ["IBM", "based_in", "New York"],
        ["International Business Machines Corporation", "owns", "Red Hat"]
    ],
    [
        ["IBM", "acquired", "Red Hat"],
        ["IBM", "has_location", "Armonk"]
    ]
]


**Expected Output Format**:
- Each collection has aligned entities and relationships, ensuring consistency across all collections.
- All variations of the same **entity** are unified into a single standardized name across all collections.
- All variations of the same **relationship** are unified into a single standardized form across all collections.
- **The number of triplets in the output must match the number in the input, and the order of triplets in the output must align exactly with the order in the input.**
- Ensure that the output is **valid JSON** format.

Example **Output**:
```json
{{
"aligned_triplets": [
    [
        ["IBM", "headquartered_in", "New York"],
        ["IBM", "headquartered_in", "New York"],
        ["IBM", "owns", "Red Hat"]
    ],
    [
        ["IBM", "owns", "Red Hat"],
        ["IBM", "has_location", "Armonk"]
    ]
]
}}
```


### Task Instructions:
1. Identify different expressions for the same entity (e.g., "IBM" and "International Business Machines Corporation") across all collections, and standardize them to one name.
2. Identify different expressions of the same relationship (e.g., "headquartered_in" and "based_in") across all collections, and standardize them to one form.
3. Return the aligned result as a **valid JSON object** with the key `aligned_triplets` containing the aligned triplets, ensuring entities and relationships are consistent across all collections
4. **The output must exactly match the input in terms of the number and order of triplets**. Provide only the final aligned result—no explanation or analysis.

**Input**:
{input_data}

**Output**:
"""


prompt_extract_triplest_str = """
#### Process
**Establish Triplets**: Extract triples from the provided context in the order they appear in the text. Each triple must follow the format: `["Subject Entity", "Relation", "Object Entity"]`. When constructing triples, avoid using pronouns (e.g., it, she, they, this game, this song) as Subject Entity or Object Entity. Instead, resolve pronouns based on the context and replace them with explicit entities. Additionally, the “Relation” should have a specific and clear semantic meaning to clearly reflect the connection between the subject entity and the object entity.  If the context provides time-related, number-related, or location-specific information, ensure it is included in the triples for completeness.

Your final response should follow this format:

**Output:**
```json
{{
    "triplets": # type: List
    [
        ["subject", "predicate", "object"]
    ],
}}
```

### Example:

**Input:**
The 2022 and 2023 Citrus Bowl showcased exciting matchups, with the Iowa Hawkeyes defeating the Kentucky Wildcats 20–17 in 2022, and the Purdue Boilermakers dominating the Tennessee Volunteers 63–7 in 2023.

Walmart Inc. (formerly Wal-Mart Stores, Inc.) is an American multinational retail corporation that operates a chain of hypermarkets (also called supercenters), discount department stores, and grocery stores in the United States, headquartered in Bentonville, Arkansas.[10] The company was founded by brothers Sam and James "Bud" Walton in nearby Rogers, Arkansas in 1962 and incorporated under Delaware General Corporation Law on October 31, 1969. It also owns and operates Sam's Club retail warehouses.[11][12]

As of October 31, 2022, Walmart has 10,586 stores and clubs in 24 countries, operating under 46 different names.[2][3][4] The company operates under the name Walmart in the United States and Canada, as Walmart de México y Centroamérica in Mexico and Central America, and as Flipkart Wholesale in India.

The 2022 Kentucky Derby took place on Saturday, May 7, 2022, at Churchill Downs in Louisville, Kentucky. It was the 148th running of the Kentucky Derby, ...

**Output:**
```json
{{
"triplets": [
  ["2022 Citrus Bowl", "featured", "an exciting matchup"],
  ["2023 Citrus Bowl", "featured", "an exciting matchup"],
  ["Iowa Hawkeyes", "defeated with a score of 20-17", "Kentucky Wildcats"],
  ["Iowa Hawkeyes", "won", "2022 Citrus Bowl"],
  ["Purdue Boilermakers", "defeated with a score of 63-7", "Tennessee Volunteers"],
  ["Purdue Boilermakers", "won", "2023 Citrus Bowl"]
  ["Walmart Inc.", "is", "an American multinational retail corporation"],
  ["Walmart Inc.", "operates", "a series of large supermarkets"],
  ["Walmart Inc.", "operates", "discount department stores"],
  ["Walmart Inc.", "operates", "grocery stores in the United States"],
  ["Walmart Inc.", "is headquartered in", "Bentonville, Arkansas"],
  ["Walmart Inc.", "was founded by", "Sam Walton"],
  ["Walmart Inc.", "was founded by", "James 'Bud' Walton"],
  ["Walmart Inc.", "place of founding is", "Rogers, Arkansas"],
  ["Walmart Inc.", "time of founding is", "1962"],
  ["Walmart Inc.", "was incorporated under the", "Delaware General Corporation Law"],
  ["Walmart Inc.", "was incorporated on", "October 31, 1969"],
  ["Walmart Inc.", "owns and operates", "Sam's Club retail warehouses"]
  ["Walmart", "has as of October 31, 2022", "10,586 stores and clubs"],
  ["Walmart", "as of October 31 2022 has stores and clubs in", "24 countries"],
  ["Walmart", "as of October 31 2022 operates under", "46 different names"],
  ["Walmart", "operates under the name", "Walmart in the United States"],
  ["Walmart", "operates under the name", "Walmart in Canada"],
  ["Walmart", "operates under the name", "Walmart de México y Centroamérica in Mexico"],
  ["Walmart", "operates under the name", "Walmart de México y Centroamérica in Central America"],
  ["Walmart", "operates under the name", "Flipkart Wholesale in India"]
  ["The 2022 Kentucky Derby", "took place on", "Saturday, May 7, 2022"],
  ["The 2022 Kentucky Derby", "took place at", "Churchill Downs"],
  ["Churchill Downs", "is located in", "Louisville, Kentucky"],
  ["The 2022 Kentucky Derby", "was the", "148th running of the Kentucky Derby"]
]
}}
```

### Task:
Your task is to perform knowledge graph triplet extraction on the following text.

**Input:**
{context}

**Output:**
"""
