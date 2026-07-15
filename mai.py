import random
import pandas as pd
import matplotlib.pyplot as plt
from faker import Faker

# Initialize Faker
fake = Faker()

# Set a seed for reproducibility
Faker.seed(42)
random.seed(42)

# List to hold our student records
students_data = []

# Generate data for 50 students
for i in range(1, 51):
    roll_no = f"ROLL-2026-{i:02d}"
    name = fake.name()
    
    # Generate realistic email
    email_domain = random.choice(["gmail.com", "yahoo.com", "outlook.com", "college.edu"])
    clean_name = "".join(e for e in name.lower() if e.isalnum() or e == " ").replace(" ", ".")
    email = f"{clean_name}@{email_domain}"
    
    # Generate random marks for 5 subjects (out of 100)
    math = random.randint(40, 100)
    english = random.randint(40, 100)
    kannada = random.randint(40, 100)
    chemistry = random.randint(40, 100)
    physics = random.randint(40, 100)
    
    # Calculations
    total_marks = math + english + kannada + chemistry + physics
    percentage = round((total_marks / 500) * 100, 2)
    
    # Append all data
    students_data.append({
        "Roll No": roll_no,
        "Name": name,
        "Email": email,
        "Math": math,
        "English": english,
        "Kannada": kannada,
        "Chemistry": chemistry,
        "Physics": physics,
        "Total Marks": total_marks,
        "Percentage (%)": percentage
    })

# Convert to Pandas DataFrame
df = pd.DataFrame(students_data)

# Save to CSV
output_file = "student_marksreport.csv"
df.to_csv(output_file, index=False)
print(f"✅ Generated 50 student records and saved to '{output_file}'!\n")

# --- GRAPH GENERATION PART ---

# Sort by Percentage in descending order
df_sorted = df.sort_values(by="Percentage (%)", ascending=False)

# Define figure and setup plot size
fig, ax = plt.subplots(figsize=(14, 6))

# Create the bar chart
bars = ax.bar(df_sorted["Roll No"], df_sorted["Percentage (%)"], color="#4a90e2", edgecolor="black", alpha=0.8)

# Add titles and axis labels
ax.set_title("Student Percentages (Highest to Lowest)", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Student Roll Number", fontsize=12, labelpad=10)
ax.set_ylabel("Percentage (%)", fontsize=12, labelpad=10)

# Format axes for clean readability
plt.xticks(rotation=90, fontsize=9)
plt.yticks(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_ylim(0, 105)

# Adjust layout automatically so text elements don't overlap
plt.tight_layout()

# 1. Save the plot image
output_image = "student_percentages.png"
plt.savefig(output_image, dpi=300)
print(f"📊 Graph successfully saved as '{output_image}'!")

# 2. POP UP THE GRAPH WINDOW
print("💡 Opening the graph window now...")
plt.show()