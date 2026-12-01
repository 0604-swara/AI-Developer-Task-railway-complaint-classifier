# Railway Passenger Complaint Classification API

## 1. Setup & Installation

### Prerequisites
- Python 3.10 or higher
- MongoDB Community Server
- Postman

### Clone the Repository

```bash
git clone https://github.com/0604-swara/AI-Developer-Task-railway-complaint-classifier.git
cd AI-Developer-Task-railway-complaint-classifier
```

### Create and Activate Virtual Environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root:

```env
MONGODB_URL=mongodb://localhost:27017/
DATABASE_NAME=railway_complaints
```

Ensure MongoDB Community Server is running.

### Train the Model

```bash
python train.py
```

The trained model will be saved in `models/complaint_classifier.joblib`.

### Run the API

```bash
uvicorn app.main:app --reload
```

API URL: `http://127.0.0.1:8000`

Swagger Documentation: `http://127.0.0.1:8000/docs`

## 2. Classification Model & Department Mapping

### Model Used

The project uses a **TF-IDF Vectorizer with Logistic Regression** for supervised text classification.

- TF-IDF converts complaint text into numerical features.
- Unigrams and bigrams capture individual words and word combinations.
- English stop words are removed.
- Logistic Regression predicts the most suitable department.
- `predict_proba()` generates scores for all six departments.
- The department with the highest score is selected as the predicted department.

### Dataset & Training

- 72 curated railway complaint examples.
- 6 department categories.
- 12 examples per department.
- 80:20 stratified train-test split.
- Model evaluation accuracy: 60% on the initial test split.

The trained model is saved as `models/complaint_classifier.joblib`.

### Department Label Mapping

| Department | Complaint Examples |
|---|---|
| Cleanliness & Sanitation | Dirty coaches, washrooms, garbage |
| Electrical & AC Maintenance | AC failure, lighting, electrical issues |
| Ticketing & Refunds | Ticket booking, cancellation, refund issues |
| Security & RPF | Theft, harassment, security concerns |
| Catering & Pantry | Food quality, overcharging, pantry services |
| Punctuality & Train Operations | Train delays, cancellations, scheduling |

## 3. Postman Testing & MongoDB Logs

The API was tested using Postman for the following scenarios:

1. Single complaint classification across different departments.
2. Batch complaint classification.
3. Invalid short complaint input (HTTP 400).
4. Successful API responses (HTTP 200).

The exported Postman collection is included in the project as:

`postman_collection.json`

### Postman Execution Screenshots

**Single Complaint Classification**

![Single complaint API testing](screenshots/1.%20Single%20request%20api%20testing.PNG)

**Batch Complaint Classification**

![Batch complaint API testing](screenshots/3.%20Batch%20request%20api%20testing.PNG)

**Invalid Complaint Input (HTTP 400)**

![Invalid complaint API testing](screenshots/2.%20Invalid%20request%20api%20testing.PNG)

**Swagger API Documentation**

![Swagger API documentation](screenshots/4.%20Swagger%20api%20testing.PNG)

### MongoDB API Logs

MongoDB stores API request and response details in:

- Database: `railway_complaints`
- Collection: `api_logs`

Each log contains:
- Endpoint
- HTTP method
- Client IP
- Request payload
- Response payload
- Status code
- Response time
- Timestamp

**MongoDB Log Screenshot**

![MongoDB API logs](screenshots/5.%20MongoDB%20api_logs.PNG.PNG)

## 4. Public AI Tool Conversation Links

The following public conversation link documents the AI assistance used during development:

- ChatGPT: https://chatgpt.com/share/6b0e7ab4-f7e4-83ec-aa75-4624246531db
