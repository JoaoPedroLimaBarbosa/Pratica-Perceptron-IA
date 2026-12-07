<img width="498" height="483" alt="fig1" src="https://github.com/user-attachments/assets/7afa3943-6fb3-4924-954c-0ba839f369b6" />
# Meu primeiro perceptron

Atividade prática da disciplina de **Inteligência Artificial (Unidade III, Aula 7)**. A ideia era entender como um neurônio artificial aprende sozinho os próprios pesos, primeiro implementando o perceptron do zero com NumPy e depois usando o `Perceptron` do scikit-learn em um problema real (diagnóstico de câncer de mama).

## O que tem aqui

```
.
├── IA_U3_Aula7_Pratica_Perceptron.ipynb   # notebook resolvido, já executado          
└── README.md
```

## Como rodar

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook IA_U3_Aula7_Pratica_Perceptron.ipynb
```

Também abre direto no Google Colab. A base de câncer vem do próprio scikit-learn (`load_breast_cancer`), então não precisa baixar nada.

## Parte 1: perceptron do zero

Implementei `prever(x, w, b)` e `treinar_perceptron(...)` só com NumPy, seguindo a regra delta da aula:

```
u = w · x + b
y = 1 se u >= 0, senão 0
e = d - y
w <- w + eta * e * x
b <- b + eta * e
```

O treino percorre os exemplos na ordem, atualiza logo depois de cada erro e para quando uma época inteira passa sem errar (ou ao chegar em `max_epocas`). Os pesos iniciais são copiados pra função não alterar o vetor original.

Com o ponto de partida da aula (`w = (0; 0,2)`, `b = -0,3`, `eta = 0,2`):

| Porta | Erros por época | Pesos finais |
|---|---|---|
| AND | `[1, 1, 0]` | `w = (0,2; 0,2)`, `b = -0,3` |
| XOR (20 épocas) | `[3, 2, 2, 3, 4, 4, 4, ...]` | não converge |

Bateu com a tabela dos slides linha por linha, e as células de verificação do notebook passaram.

**Por que o XOR não converge?** Ele não é linearmente separável. O perceptron só traça uma reta, e no XOR os pontos (0,1) e (1,0) são de uma classe e (0,0) e (1,1) da outra, em diagonal. Nenhuma reta separa isso, então a cada correção ele estraga outro exemplo e entra em ciclo. Esse foi o limite mostrado por Minsky e Papert em 1969.

## Parte 2: portas lógicas no scikit-learn

`Perceptron(eta0=0.2, max_iter=100, tol=None, shuffle=False, random_state=0)` treinado sobre as portas:

| Porta | `coef_` | `intercept_` | `n_iter_` | Acurácia |
|---|---|---|---|---|
| AND | (0,4; 0,2) | -0,4 | 100 | 1,0 |
| OR | (0,4; 0,4) | -0,2 | 100 | 1,0 |
| XOR | (0; 0) | 0 | 100 | 0,5 |

Fronteiras aprendidas:

<p>
<img width="498" height="483" alt="fig1" src="https://github.com/user-attachments/assets/8aedecbb-0aed-42e1-9f89-aa3ff4768229" />
<img width="498" height="483" alt="fig2" src="https://github.com/user-attachments/assets/6ef556b7-c703-4a1a-8d58-396e99ca4a15" />
</p>

Pontos que valem anotar:

- Os pesos do AND diferem dos do meu perceptron porque o scikit-learn começa com pesos zerados e só dispara quando `u > 0`. As duas soluções funcionam, já que existem várias retas que separam o AND.
- `n_iter_` é 100 porque `tol=None` desliga o critério de parada, então ele roda todas as épocas mesmo depois de zerar os erros.
- No XOR ele termina com `w = 0`, `b = 0` e acurácia 0,5 (equivalente a chutar).

## Parte 3: diagnóstico de câncer de mama

Base *Breast Cancer Wisconsin*: 569 exames, 30 medidas por exame. Na base original `0 = maligno`, então inverti pra deixar **1 = maligno**: são 212 malignos e 357 benignos.

Separação 75% treino / 25% teste com `stratify=y` e `random_state=42` (426 treino, 143 teste, sendo 53 malignos no teste).

| Modelo | Acurácia | Falsos negativos | Falsos positivos | Recall (maligno) |
|---|---|---|---|---|
| Perceptron sem padronização | 0,902 | 13 | 1 | 0,75 |
| `StandardScaler` + Perceptron | 0,965 | 4 | 1 | 0,92 |

<p>
  <img width="600" height="509" alt="fig3" src="https://github.com/user-attachments/assets/33e783a4-1c41-4b5b-9911-b04f9adc6c31" />
  <img width="600" height="509" alt="fig4" src="https://github.com/user-attachments/assets/f82eb923-d26d-4e21-bb0d-8980cb121235" />
</p>

**Qual erro é pior?** O falso negativo: dizer que o tumor é benigno quando é maligno deixa a paciente sem tratamento. Por isso a métrica que guia a escolha é o **recall da classe maligno**, não a acurácia.

**Efeito da padronização:** as 30 features têm escalas muito diferentes (`mean area` na casa dos milhares, `mean smoothness` perto de 0,1). Sem padronizar, as de escala grande dominam o `u` e os pesos oscilam. Com o `StandardScaler` no pipeline, todas ficam com média 0 e desvio 1, o recall sobe de 75% para 92% e os falsos negativos caem de 13 para 4. Usar pipeline também evita vazamento de dados, porque média e desvio são aprendidos só no treino.

## Parte 4: hiperparâmetros

Pipeline com `StandardScaler`, variando `eta0` e `max_iter`:

| eta0 | max_iter | n_iter_ | Acurácia | Recall (maligno) |
|---|---|---|---|---|
| 0,01 | 5 | 5 | 0,979 | 0,981 |
| 0,01 | 1000 | 8 | 0,965 | 0,925 |
| 0,1 | 5 | 5 | 0,979 | 0,981 |
| 0,1 | 1000 | 8 | 0,965 | 0,925 |
| 1,0 | 5 | 5 | 0,979 | 0,981 |
| 1,0 | 1000 | 8 | 0,965 | 0,925 |

- **`eta0` não mudou nada.** Como os pesos começam em zero e o degrau só olha o sinal de `u`, mudar a taxa só multiplica todos os pesos pelo mesmo fator e a fronteira fica no mesmo lugar.
- **`max_iter` mudou o resultado.** Com 1000 ele parou sozinho em 8 épocas por causa do `tol`, e ficou um pouco pior no teste que o de 5 épocas. Como a base não é perfeitamente separável por uma reta, o perceptron oscila, e a diferença é de poucos exames. Eu não tiraria a conclusão de que menos épocas é sempre melhor; pra decidir direito precisaria de validação cruzada.

## O que eu levei disso

- O perceptron é simples (um laço dentro de outro), mas só resolve problemas linearmente separáveis.
- Acurácia sozinha não basta: em diagnóstico o que importa é não deixar passar caso maligno.
- Padronizar os dados fez mais diferença do que mexer em qualquer hiperparâmetro.
- O XOR fica como gancho pra próxima aula, com várias camadas e backpropagation.

## Tecnologias

Python, NumPy, pandas, matplotlib e scikit-learn.
