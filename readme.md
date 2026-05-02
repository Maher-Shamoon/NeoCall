=> To create cond venv(3.12 is the stable version for langgraph)
// conda create -p venv python==3.12

=> to run the venv
// conda activate venv/

=> To run the python file(e.g. app.py)
// python app.py

=> to create the venv n selecting the kernel

// conda create -n myenv python=3.11
// conda activate myenv
// pip install -r requirements.txt
// pip install ipykernel
// python -m ipykernel install --user --name myenv --display-name "Python (myenv)"

=> to check which interpreter the project is using(run inside the jupyter notebook cell)
// import sys
// print(sys.executable)

<!-- os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1" # the middle man i.e. openrouter.ai to access the openai models for free. check=> https://www.youtube.com/watch?v=uCq40-sRrKE -->
