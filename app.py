import gradio as gr
import pandas as pd
import pickle
import numpy as np

#load the model
with open("student_rf_pipeline.pkl", "rb") as file:
    model=pickle.load(file)

#main logic
def predict_gpa(gender,age,address,famsize,pstatus,
                M_edu,F_edu,M_job,F_job,relationship,smoker,
                tuition_fee,time_friend,ssc_result):
    
    input_df=pd.DataFrame([[
        gender,age,address,famsize,pstatus,
        M_edu,F_edu,M_job,F_job,relationship,smoker,
        tuition_fee,time_friend,ssc_result
    ]],
    columns=[
        'gender','age','address','famsize','pstatus',
        'M_edu','F_edu','M_job','F_job','relationship','smoker',
        'tuition_fee','time_friend','ssc_result'
    ]
    )
    prediction=model.predict(input_df)[0]

    #return formated result(Clipped 0-5)
    return f"Predicted HSC Result:{np.clip(prediction,0,5): .2f}"

    #cliping

    return np.clip(prediction,0,5)

input=[
    gr.Radio("M", "F",label="Gender"),
    gr.Number(label= "Age",value=18),
    gr.Radio(["Urban","Rural"],label="Address"),
    gr.Radio(["GT3","LE"],label="Family Size"),
    gr.Radio(["Together","Apart"],label="parent Status"),
    gr.Slider(0,4,step=1,label="Mother's Edu"),
    gr.Slider(0,4,step=1,label="Father's Edu"),
    gr.Dropdown(["At_home","Health","Other","Services","Teacher"], label="Mother's Job"),
    gr.Dropdown(["Teacher","Other","Services","Health","Business","Farmer"], label="Father's Job"),

    gr.Radio(["Yes","No"],label="Relationship"),
    gr.Radio(["Yes","No"],label="Smoker"),
    gr.Number(label="Tuition Fee"),
    gr.Number(1,5,step=1,label="Time with Friends"),
    gr.Number(label="SSC Result(GPA)")
]


#interface
app=gr.Interface(
    fn=predict_gpa,
    inputs=input,
    outputs="text",
    title="HSC predictor"
)

#launch
app.launch()