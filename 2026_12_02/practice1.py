import calculator

print(calculator.add(3, 5))
print(calculator.subtract(60,25))
print(calculator.PI)

print(__name__) #印出__main__
print(type(__name__)) #印出<class 'str'>

if __name__ == "__main__": #表示進入點，否則多為module
    print(calculator.add(3, 5))
    print(calculator.subtract(60,25))
    print(calculator.PI)