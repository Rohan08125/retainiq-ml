# IBM Telco data dictionary

The source is IBM's public Telco Customer Churn sample for a fictional telecom business. IBM distributes the source repository under Apache License 2.0. The unchanged CSV is preserved locally with attribution. The RetainIQ code license is listed separately in the repository root. [IBM source CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) · [IBM repository license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE)

| Column | Meaning and values |
| --- | --- |
| customerID | Unique sample identifier for cohort display only |
| gender | Female or Male as represented in the sample |
| SeniorCitizen | 0 for No and 1 for Yes |
| Partner | Whether a customer has a partner, Yes or No |
| Dependents | Whether a customer has dependents, Yes or No |
| tenure | Completed months with the provider, nonnegative integer |
| PhoneService | Phone service subscription, Yes or No |
| MultipleLines | Multiple lines, Yes, No, or No phone service |
| InternetService | DSL, Fiber optic, or No |
| OnlineSecurity | Security add-on, Yes, No, or No internet service |
| OnlineBackup | Backup add-on, same service categories |
| DeviceProtection | Device protection add-on, same service categories |
| TechSupport | Technical support subscription, same service categories |
| StreamingTV | TV streaming add-on, same service categories |
| StreamingMovies | Movie streaming add-on, same service categories |
| Contract | Month-to-month, One year, or Two year |
| PaperlessBilling | Paperless billing, Yes or No |
| PaymentMethod | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| MonthlyCharges | Current monthly charge in dataset currency units |
| TotalCharges | Cumulative charge in dataset currency units. Blank strings become null. |
| Churn | Observed churn label, Yes or No |

The sample has **7,043 rows and 21 columns** including 19 model inputs, one ID and one outcome. SHA-256 is `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` for the preserved file. Use `python -m src.data_loader download` to retrieve and verify the original bytes. `python -m src.data_loader fixture` writes explicitly synthetic QA data separately. No external data joins are performed.

The scoring schema requires every model field but accepts explicit nulls. Missing numerical features use training medians and missing categories use a dedicated token. The public sample has limited demographic categories and lacks timestamps and outcomes for auditing a live prediction horizon. Check field timing and group performance before applying this design to operational data.
