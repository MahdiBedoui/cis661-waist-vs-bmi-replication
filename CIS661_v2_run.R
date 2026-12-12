# CIS 661 Group Project B - final analysis (run in RStudio, about 11 minutes)
# Downloads NHANES 2017-2018 (DEMO_J, BMX_J, DIQ_J) from the CDC, runs all analyses,
# saves the log and figures in Documents/CIS661_v2.
out_dir <- path.expand("~/CIS661_v2"); dir.create(out_dir, showWarnings = FALSE)
need <- c("dplyr","ranger","survey","xgboost","pROC","tableone","caret","glmnet","ggplot2","haven")
miss <- need[!sapply(need, requireNamespace, quietly = TRUE)]
if (length(miss)) install.packages(miss, repos = "https://cloud.r-project.org")
log_con <- file(file.path(out_dir, "R_output_log.txt"), open = "wt")
sink(log_con, split = TRUE)
png(file.path(out_dir, "fig%d.png"), width = 1400, height = 1000, res = 150)
library(dplyr)
library(ranger)
library(haven)
library(survey)
library(xgboost)
library(pROC)
library(tableone)
library(caret)
library(glmnet)   # v2: loaded up front (was loaded mid-script)
library(ggplot2)  # v2: needed for the SHAP dependence plot

set.seed(42)

# v2: every hyperparameter in one place so the report can cite them
SEED       <- 42
XGB_PARAMS <- list(objective = "binary:logistic", eval_metric = "auc",
                   max_depth = 3, eta = 0.05, subsample = 0.8)
XGB_ROUNDS <- 100
RF_TREES   <- 500
N_BOOT     <- 1000   # bootstrap resamples for weighted AUROC CIs (same as original paper)

get_nhanes <- function(f) {
  dest <- file.path(out_dir, paste0(f, ".xpt"))
  if (!file.exists(dest)) {
    urls <- c(sprintf("https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/%s.xpt", f),
              sprintf("https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/%s.XPT", f))
    for (u in urls) { ok <- try(download.file(u, dest, mode = "wb", quiet = TRUE), silent = TRUE)
      if (!inherits(ok, "try-error") && file.exists(dest) && file.size(dest) > 10000) break }
  }
  as.data.frame(haven::zap_labels(haven::read_xpt(dest)))
}
demo <- get_nhanes("DEMO_J")
bmx  <- get_nhanes("BMX_J")
diq  <- get_nhanes("DIQ_J")

merged_df <- demo %>%
  inner_join(bmx, by = "SEQN") %>%
  inner_join(diq, by = "SEQN") # N = 8,366

df_filtered <- merged_df %>%
  filter(RIDAGEYR >= 18) %>%                      # Step 1: Adult Filter (N = 5,533)
  filter(!is.na(BMXBMI) & !is.na(BMXWAIST)) %>%    # Step 2: Valid Anthropometrics (N = 5,175)
  filter(DIQ010 %in% c(1, 2)) %>%                 # Step 3: Definitive Diagnosis (N = 5,015)
  mutate(
    T2DM     = ifelse(DIQ010 == 1, 1, 0), # Primary Target: 1 = Doctor diagnosed diabetes, 0 = No diabetes
    T2DM_exp = ifelse(DIQ010 == 1 | DIQ050 == 1 | DIQ070 == 1, 1, 0), # Sensitivity outcome: Diagnosis OR insulin/meds
    Age      = RIDAGEYR, # Rename age in years
    BMI      = BMXBMI,# Rename Body Mass Index (kg/m^2)
    WC       = BMXWAIST, # Rename Waist Circumference (cm)
    Weight   = WTMEC2YR # NHANES 2-year examination sampling weight
  )
# Print final sample size (N = 5,015) and unweighted diabetes prevalence:
cat("Cohort Size N =", nrow(df_filtered), "| T2DM Prevalence:", round(mean(df_filtered$T2DM)*100, 1), "%\n")


# Create Table 1 object
table1_obj <- CreateTableOne(
  vars   = c("Age", "BMI", "WC"), 
  strata = "T2DM", 
  data   = df_filtered, 
  test   = TRUE
)

# Extract matrix
table1_matrix <- print(table1_obj, smd = TRUE, printToggle = FALSE)

# Convert to data frame and drop the empty 'test' column
table1_df <- as.data.frame(table1_matrix)
if ("test" %in% colnames(table1_df)) {
  table1_df$test <- NULL
}

# Render formatted gt table with aligned headers
print(table1_df)

# Define the survey design object using sampling weights from NHANES
survey_design <- svydesign(ids = ~1, weights = ~Weight, data = df_filtered)

# Fit the weighted survey logistic regression model predicting diabetes status
# (weights only, no strata/PSU: this matches what the original paper did)
weighted_glm <- svyglm(T2DM ~ Age + WC + BMI, design = survey_design, family = quasibinomial())

# v2: full NHANES complex design (strata + PSU), built on ALL participants and then
# subset, which is the CDC-recommended way. Report this as a robustness check:
# it gives correct (wider) confidence intervals that the original paper did not compute.
full_df <- merged_df %>%
  mutate(T2DM = ifelse(DIQ010 == 1, 1, 0), Age = RIDAGEYR, BMI = BMXBMI, WC = BMXWAIST,
         incl = RIDAGEYR >= 18 & !is.na(BMXBMI) & !is.na(BMXWAIST) & DIQ010 %in% c(1, 2))
full_design <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WTMEC2YR,
                         nest = TRUE, data = full_df)
complex_glm <- svyglm(T2DM ~ Age + WC + BMI, design = subset(full_design, incl),
                      family = quasibinomial())
print(exp(cbind(OR = coef(complex_glm), confint(complex_glm))))

# Print summary statistics including coefficients, standard errors, and p-values
print(summary(weighted_glm))

# Extract 95% confidence intervals for the model coefficients
ci_bounds <- confint(weighted_glm)

# Combine log-odds coefficients and confidence intervals into one matrix
combined_matrix <- cbind(OR = coef(weighted_glm), ci_bounds)

# Exponentiate values to convert log-odds to Odds Ratios (OR) and 95% CIs
or_table <- exp(combined_matrix)

# Display the calculated Odds Ratios and 95% confidence intervals in the console
print(or_table)

# Ensure dataset uses MEC Exam Weights (WTMEC2YR)
df_filtered$Weight <- df_filtered$WTMEC2YR 

train_idx <- createDataPartition(df_filtered$T2DM, p = 0.80, list = FALSE)
train_set <- df_filtered[train_idx, ]
test_set  <- df_filtered[-train_idx, ]

# 1. Clean data & strictly restrict to 3 features
feature_cols <- c("Age", "BMI", "WC")

train_clean <- data.frame(
  T2DM   = as.numeric(as.character(train_set$T2DM)),
  Age    = as.numeric(train_set$Age),
  BMI    = as.numeric(train_set$BMI),
  WC     = as.numeric(train_set$WC),
  Weight = as.numeric(train_set$Weight)
)

test_clean <- data.frame(
  T2DM   = as.numeric(as.character(test_set$T2DM)),
  Age    = as.numeric(test_set$Age),
  BMI    = as.numeric(test_set$BMI),
  WC     = as.numeric(test_set$WC),
  Weight = as.numeric(test_set$Weight)
)

train_clean <- na.omit(train_clean)
test_clean  <- na.omit(test_clean)

# Normalize sample weights (mean == 1)
train_clean$Weight_norm <- train_clean$Weight / mean(train_clean$Weight)
test_clean$Weight_norm  <- test_clean$Weight / mean(test_clean$Weight)

# Scale continuous features (z-score standardization as in scikit-learn)
train_scaled <- train_clean
test_scaled  <- test_clean

scale_means <- colMeans(train_clean[, feature_cols])
scale_sds   <- apply(train_clean[, feature_cols], 2, sd)

train_scaled[, feature_cols] <- scale(train_clean[, feature_cols], center = scale_means, scale = scale_sds)
test_scaled[, feature_cols]  <- scale(test_clean[, feature_cols], center = scale_means, scale = scale_sds)

# ------------------------------------------------------------------------------
# Model A: L2-Regularized Logistic Regression (glmnet alpha = 0, C = 1.0)
# ------------------------------------------------------------------------------
X_train_scale <- as.matrix(train_scaled[, feature_cols])
X_test_scale  <- as.matrix(test_scaled[, feature_cols])

# v2: comment corrected. Lambda is chosen by 10-fold CV (lambda.min), it is NOT
# fixed to scikit-learn's C = 1.0 default used in the original paper.
cv_lr <- cv.glmnet(
  x            = X_train_scale, 
  y            = train_clean$T2DM, 
  weights      = train_clean$Weight_norm, 
  family       = "binomial", 
  alpha        = 0, # Ridge / L2 penalty
  type.measure = "auc"
)

pred_lr <- as.numeric(predict(cv_lr, newx = X_test_scale, s = "lambda.min", type = "response"))

# ------------------------------------------------------------------------------
# Model B: Random Forest (ranger)
# ------------------------------------------------------------------------------
train_clean$T2DM_fac <- factor(train_clean$T2DM, levels = c(0, 1))
rf_formula           <- reformulate(feature_cols, response = "T2DM_fac")

rf_model <- ranger(
  formula      = rf_formula,
  data         = train_clean,
  case.weights = train_clean$Weight_norm,
  num.trees    = RF_TREES,
  probability  = TRUE,
  seed         = SEED
)
pred_rf <- predict(rf_model, data = test_clean)$predictions[, "1"]

# ------------------------------------------------------------------------------
# Model C: XGBoost Classifier
# ------------------------------------------------------------------------------
X_train <- as.matrix(train_clean[, feature_cols])
X_test  <- as.matrix(test_clean[, feature_cols])

dtrain <- xgb.DMatrix(data = X_train, label = train_clean$T2DM, weight = train_clean$Weight_norm)
dtest  <- xgb.DMatrix(data = X_test, label = test_clean$T2DM)

xgb_params <- XGB_PARAMS

set.seed(SEED)
xgb_model <- xgb.train(params = xgb_params, data = dtrain, nrounds = XGB_ROUNDS)
pred_xgb  <- predict(xgb_model, dtest)

get_auc_ci <- function(preds, labels) {
  roc_obj <- roc(labels, as.numeric(preds), quiet = TRUE)
  ci_res  <- ci.auc(roc_obj)
  sprintf("%.4f (95%% CI: %.4f-%.4f)", as.numeric(auc(roc_obj)), ci_res[1], ci_res[3])
}

# v2: SURVEY-WEIGHTED AUROC, the metric the original paper reports.
# The paper used WTMEC2YR "for training and evaluation" with 1,000 weighted
# bootstrap resamples of the test set. pROC::auc() above is UNWEIGHTED, so the
# two sets of numbers are not directly comparable.
weighted_auc <- function(score, y, w) {
  pos <- y == 1
  cmp <- outer(score[pos], score[!pos], function(a, b) (a > b) + 0.5 * (a == b))
  sum(w[pos] * (cmp %*% w[!pos])) / (sum(w[pos]) * sum(w[!pos]))
}
get_wauc_ci <- function(preds, labels, w, B = N_BOOT) {
  preds <- as.numeric(preds)
  est <- weighted_auc(preds, labels, w)
  set.seed(SEED)
  boot <- replicate(B, {
    i <- sample(seq_along(labels), replace = TRUE)
    weighted_auc(preds[i], labels[i], w[i])
  })
  ci <- quantile(boot, c(0.025, 0.975), na.rm = TRUE)
  sprintf("%.4f (95%% CI: %.4f-%.4f)", est, ci[1], ci[2])
}

# 1. Create data frame (both metrics side by side)
table2_df <- data.frame(
  Model = c("Logistic Regression (L2)", "Random Forest", "XGBoost"),
  `Unweighted AUROC (95% CI)` = c(
    get_auc_ci(pred_lr,  test_clean$T2DM),
    get_auc_ci(pred_rf,  test_clean$T2DM),
    get_auc_ci(pred_xgb, test_clean$T2DM)
  ),
  `Survey-weighted AUROC (95% CI)` = c(
    get_wauc_ci(pred_lr,  test_clean$T2DM, test_clean$Weight),
    get_wauc_ci(pred_rf,  test_clean$T2DM, test_clean$Weight),
    get_wauc_ci(pred_xgb, test_clean$T2DM, test_clean$Weight)
  ),
  `Original paper (weighted)` = c("0.8402 (0.8022-0.8756)",
                                  "0.8391 (0.7992-0.8760)",
                                  "0.8225 (0.7746-0.8682)"),
  check.names = FALSE
)

# 2. Table
print(table2_df, right=FALSE)

#Graphing 
# 1. Compute ROC objects
roc_lr  <- roc(test_clean$T2DM, pred_lr, quiet = TRUE)
roc_rf  <- roc(test_clean$T2DM, pred_rf, quiet = TRUE)
roc_xgb <- roc(test_clean$T2DM, pred_xgb, quiet = TRUE)

# 2. Base R plot anchored at (0,0)
par(bty = "l")
plot(1 - roc_lr$specificities, roc_lr$sensitivities, type = "l", 
     col = "#1f77b4", lwd = 2, lty = 1, xlim = c(0, 1), ylim = c(0, 1), 
     xaxs = "i", yaxs = "i", xlab = "1 - Specificity (false positive rate)", 
     ylab = "Sensitivity (true positive rate)")

segments(0, 0, 1, 1, lty = 3, lwd = 1.2)
lines(1 - roc_rf$specificities,  roc_rf$sensitivities,  col = "#e6550d", lwd = 2, lty = 2)
lines(1 - roc_xgb$specificities, roc_xgb$sensitivities, col = "#2ca02c", lwd = 2, lty = 4)

# 3. Legend
legend("bottomright", bty = "n", cex = 0.85, lwd = 1.5,
       col = c("#1f77b4", "#e6550d", "#2ca02c", "black"), lty = c(1, 2, 4, 3),
       legend = c(
         sprintf("Logistic regression (AUROC = %.3f)", auc(roc_lr)),
         sprintf("Random forest (AUROC = %.3f)", auc(roc_rf)),
         sprintf("XGBoost (AUROC = %.3f)", auc(roc_xgb)),
         "Reference"
       ))

# 1. Define feature subsets
feature_subsets <- list(
  "BMI only"                    = c("BMI"),
  "WC only"                     = c("WC"),
  "Age + BMI"                   = c("Age", "BMI"),
  "Age + WC"                    = c("Age", "WC"),
  "Age + BMI + WC (full model)" = c("Age", "BMI", "WC")
)

# 2. Compute ablation metrics
ablation_list <- lapply(names(feature_subsets), function(name) {
  f <- feature_subsets[[name]]
  X_tr <- as.matrix(train_clean[, f, drop = FALSE])
  X_te <- as.matrix(test_clean[, f, drop = FALSE])
  
  dtrain_sub <- xgb.DMatrix(data = X_tr, label = train_clean$T2DM, weight = train_clean$Weight_norm)
  dtest_sub  <- xgb.DMatrix(data = X_te, label = test_clean$T2DM)
  
  set.seed(SEED)
  fit <- xgb.train(
    params  = XGB_PARAMS,
    data    = dtrain_sub,
    nrounds = XGB_ROUNDS
  )

  preds   <- predict(fit, dtest_sub)
  roc_obj <- roc(test_clean$T2DM, as.numeric(preds), quiet = TRUE)
  ci_res  <- ci.auc(roc_obj)

  data.frame(
    `Feature set` = name,
    `AUROC`       = sprintf("%.4f", as.numeric(auc(roc_obj))),
    `95% CI`      = sprintf("%.4f-%.4f", ci_res[1], ci_res[3]),
    `Weighted AUROC (95% CI)` = get_wauc_ci(preds, test_clean$T2DM, test_clean$Weight),
    auc_num       = as.numeric(auc(roc_obj)),   # v2: kept so the bar chart reuses these exact values
    check.names   = FALSE,
    stringsAsFactors = FALSE
  )
})

table3_replicated <- do.call(rbind, ablation_list)
table3_replicated$`Original paper` <- c("0.6451 (0.5692-0.7154)", "0.7648 (0.7014-0.8193)",
                                        "0.8085 (CI not reported)", "0.8351 (0.7851-0.8785)",
                                        "0.8225 (0.7746-0.8682)")
aucs_for_plot <- setNames(table3_replicated$auc_num, table3_replicated$`Feature set`)
table3_replicated$auc_num <- NULL

# 3. Render styled gt table
print(table3_replicated, right=FALSE)

# Graphic
# v2 FIX: the old code retrained every model here WITHOUT subsample = 0.8, so the
# bar labels (e.g. BMI only = 0.617) did not match Table 3 (0.6242). The chart now
# reuses the exact Table 3 values, so the table and figure can never disagree.
aucs <- aucs_for_plot
names(aucs)[names(aucs) == "Age + BMI + WC (full model)"] <- "Age + BMI + WC\n(Full model)"

# 2. Base R Barplot (Replicating Figure 3)
bp <- barplot(
  aucs, ylim = c(0.50, 0.95), xpd = FALSE, las = 1, cex.names = 0.8,
  col = c("#0082c8", "#85b7e2", "#0082c8", "#85b7e2", "#185b9d"),
  ylab = "AUROC (independent hold-out test set)"
)
text(bp, aucs + 0.02, sprintf("%.3f", aucs), xpd = TRUE)


# 1. Native SHAP Value Extraction & Global Impact
shap_matrix <- predict(xgb_model, dtest, predcontrib = TRUE)[, feature_cols]
mean_abs_shap <- sort(colMeans(abs(shap_matrix)), decreasing = TRUE)

# v2: print the exact values so the report text quotes the same numbers as the figure
# (Part II text said 0.92 / 0.48 / 0.18, the figure showed about 1.10 / 0.75 / 0.16)
print(round(mean_abs_shap, 3))
cat("Original paper mean |SHAP|: Age 1.187, WC 0.767, BMI 0.241\n")

# v2: waist circumference where the SHAP contribution turns positive (raises predicted risk)
wc_order <- order(test_clean$WC)
wc_cross <- test_clean$WC[wc_order][which(shap_matrix[wc_order, "WC"] > 0)[1]]
cat("WC SHAP first becomes positive at about", wc_cross, "cm\n")

# Print & plot Mean |SHAP| values
par(mar = c(5, 6, 4, 2))
barplot(
  rev(mean_abs_shap), 
  horiz = TRUE, 
  las = 1, 
  col = "#1f77b4",
  xlim = c(0, 1.2),  # Extends x-axis to fit top bar cleanly
  main = "Mean Absolute SHAP Values (|SHAP|)",
  xlab = "Average Impact on Model Output Log-Odds"
)

#2. SHAP dependence plot for WC, colored by age. 
df <- data.frame(WC = test_clean$WC, SHAP_WC = shap_matrix[, "WC"], Age = test_clean$Age)

ggplot(df, aes(x = WC, y = SHAP_WC, color = Age)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = "gray50") +
  geom_point(alpha = 0.7) +
  scale_color_gradientn(
    colors = c("#2c4d75", "#7393b3", "#dca1a1", "#b33a3a"),
    limits = c(20, 80),
    name   = "Age (yrs)"
  ) +
  labs(x = "Waist circumference (cm)", y = "SHAP value for waist circumference") +
  theme_classic() -> p_dep; print(p_dep)

# v2: the instructor asked for package versions, random seed and hyperparameters
settings <- data.frame(
  Setting = c("Random seed", "Train/test split", "Logistic regression",
              "Random forest", "XGBoost", "Weights", "AUROC CIs"),
  Value = c(SEED,
            "80/20, caret::createDataPartition",
            "glmnet, alpha = 0 (L2), lambda chosen by 10-fold CV (lambda.min)",
            sprintf("ranger, %d trees, default mtry/min.node.size", RF_TREES),
            sprintf("max_depth = %d, eta = %.2f, subsample = %.1f, nrounds = %d",
                    XGB_PARAMS$max_depth, XGB_PARAMS$eta, XGB_PARAMS$subsample, XGB_ROUNDS),
            "WTMEC2YR, normalized to mean 1 for training",
            sprintf("Unweighted: DeLong (pROC). Weighted: %d bootstrap resamples", N_BOOT))
)
print(settings, right=FALSE)

pkgs <- c("xgboost", "ranger", "glmnet", "pROC", "survey", "caret", "dplyr", "haven")
print(data.frame(Package = pkgs, Version = sapply(pkgs, function(p) as.character(packageVersion(p)))))
print(R.version.string)
sessionInfo()

dev.off()
cat("\n=== 12. Repeated splits (100) ===\n")
rs_df <- demo %>% inner_join(bmx,by="SEQN") %>% inner_join(diq,by="SEQN") %>% filter(RIDAGEYR>=18, !is.na(BMXBMI), !is.na(BMXWAIST), DIQ010 %in% c(1,2)) %>%
  transmute(T2DM=ifelse(DIQ010==1,1,0), Age=RIDAGEYR, BMI=BMXBMI, WC=BMXWAIST, Weight=WTMEC2YR)
wauc <- function(s,y,w){p<-y==1; cmp<-outer(s[p],s[!p],function(a,b)(a>b)+0.5*(a==b)); sum(w[p]*(cmp%*%w[!p]))/(sum(w[p])*sum(w[!p]))}
fc <- c("Age","BMI","WC"); res <- NULL
for (s in 1:100) {
  set.seed(s); idx <- createDataPartition(factor(rs_df$T2DM), p=0.8, list=FALSE)
  tr <- rs_df[idx,]; te <- rs_df[-idx,]; tr$wn <- tr$Weight/mean(tr$Weight)
  m <- colMeans(tr[,fc]); sdv <- apply(tr[,fc],2,sd)
  Xtr <- scale(as.matrix(tr[,fc]),m,sdv); Xte <- scale(as.matrix(te[,fc]),m,sdv)
  lr <- cv.glmnet(Xtr, tr$T2DM, weights=tr$wn, family="binomial", alpha=0, type.measure="auc")
  plr <- as.numeric(predict(lr, Xte, s="lambda.min", type="response"))
  tr$f <- factor(tr$T2DM)
  rf <- ranger(f~Age+BMI+WC, data=tr, case.weights=tr$wn, num.trees=500, probability=TRUE, seed=42)
  prf <- predict(rf, te)$predictions[,"1"]
  d <- xgb.DMatrix(as.matrix(tr[,fc]), label=tr$T2DM, weight=tr$wn)
  set.seed(42); xg <- xgb.train(params=list(objective="binary:logistic",max_depth=3,eta=0.05,subsample=0.8), data=d, nrounds=100, verbose=0)
  pxg <- predict(xg, xgb.DMatrix(as.matrix(te[,fc])))
  res <- rbind(res, data.frame(seed=s,
    LR_u=as.numeric(auc(te$T2DM,plr,quiet=TRUE)), LR_w=wauc(plr,te$T2DM,te$Weight),
    RF_u=as.numeric(auc(te$T2DM,prf,quiet=TRUE)), RF_w=wauc(prf,te$T2DM,te$Weight),
    XGB_u=as.numeric(auc(te$T2DM,pxg,quiet=TRUE)), XGB_w=wauc(pxg,te$T2DM,te$Weight)))
}
q <- function(x) sprintf("mean %.3f | middle 95%% %.3f-%.3f | min %.3f max %.3f", mean(x), quantile(x,.025), quantile(x,.975), min(x), max(x))
for (v in names(res)[-1]) cat(sprintf("%-6s %s\n", v, q(res[[v]])))
cat("share of splits >= paper: LR_w", mean(res$LR_w>=0.8402), " RF_w", mean(res$RF_w>=0.8391), " XGB_w", mean(res$XGB_w>=0.8225), "\n")

write.csv(res, file.path(out_dir, "repeated_splits.csv"), row.names = FALSE)
r <- res
long <- data.frame(Model=rep(c("Logistic regression","Random forest","XGBoost"),each=nrow(r)),
                   AUROC=c(r$LR_w,r$RF_w,r$XGB_w))
paper <- data.frame(Model=c("Logistic regression","Random forest","XGBoost"), AUROC=c(0.8402,0.8391,0.8225))
p <- ggplot(long, aes(Model, AUROC)) + geom_boxplot(width=0.5, outlier.shape=NA, fill="#cfe0f1") +
  geom_jitter(width=0.12, alpha=0.35, size=1.2, color="#1f4e79") +
  geom_point(data=paper, shape=23, size=4, fill="#c0392b") +
  labs(y="Survey-weighted test AUROC", x=NULL,
       title="Test AUROC across 100 random 80/20 splits (same pipeline)",
       subtitle="Red diamond = value reported in Nam & Lee (2026), from a single split") +
  theme_classic(base_size=13)
ggsave(file.path(out_dir,"fig5_repeated_splits.png"), p, width=8, height=5.5, dpi=150)

# ==============================================================================
# 13. v3 additions: is WC better than BMI by more than chance? + extra figures
# ==============================================================================
cat("\n=== 13. WC vs BMI significance and extra figures ===\n")

# 13a. Paired DeLong tests on the main hold-out test set (same models as Table 3)
fit_xgb_set <- function(f, tr, te, wtr) {
  d <- xgb.DMatrix(as.matrix(tr[, f, drop = FALSE]), label = tr$T2DM, weight = wtr)
  set.seed(SEED)
  m <- xgb.train(params = XGB_PARAMS, data = d, nrounds = XGB_ROUNDS, verbose = 0)
  predict(m, xgb.DMatrix(as.matrix(te[, f, drop = FALSE])))
}
p_bmi   <- fit_xgb_set("BMI", train_clean, test_clean, train_clean$Weight_norm)
p_wc    <- fit_xgb_set("WC",  train_clean, test_clean, train_clean$Weight_norm)
p_agebm <- fit_xgb_set(c("Age","BMI"), train_clean, test_clean, train_clean$Weight_norm)
p_agewc <- fit_xgb_set(c("Age","WC"),  train_clean, test_clean, train_clean$Weight_norm)
t1 <- roc.test(roc(test_clean$T2DM, p_wc, quiet = TRUE), roc(test_clean$T2DM, p_bmi, quiet = TRUE), method = "delong", paired = TRUE)
t2 <- roc.test(roc(test_clean$T2DM, p_agewc, quiet = TRUE), roc(test_clean$T2DM, p_agebm, quiet = TRUE), method = "delong", paired = TRUE)
cat(sprintf("DeLong WC only vs BMI only: AUROC %.4f vs %.4f, diff %.4f, Z = %.3f, p = %.4f\n",
            t1$estimate[1], t1$estimate[2], diff(rev(t1$estimate)), t1$statistic, t1$p.value))
cat(sprintf("DeLong Age+WC vs Age+BMI: AUROC %.4f vs %.4f, diff %.4f, Z = %.3f, p = %.4f\n",
            t2$estimate[1], t2$estimate[2], diff(rev(t2$estimate)), t2$statistic, t2$p.value))

# 13b. Ablation repeated over the same 100 splits: how often does WC beat BMI?
abl <- NULL
for (s in 1:100) {
  set.seed(s); idx <- createDataPartition(factor(rs_df$T2DM), p = 0.8, list = FALSE)
  tr <- rs_df[idx, ]; te <- rs_df[-idx, ]; wn <- tr$Weight / mean(tr$Weight)
  pb <- fit_xgb_set("BMI", tr, te, wn); pw <- fit_xgb_set("WC", tr, te, wn)
  pab <- fit_xgb_set(c("Age","BMI"), tr, te, wn); paw <- fit_xgb_set(c("Age","WC"), tr, te, wn)
  abl <- rbind(abl, data.frame(seed = s,
    BMI = wauc(pb, te$T2DM, te$Weight), WC = wauc(pw, te$T2DM, te$Weight),
    AgeBMI = wauc(pab, te$T2DM, te$Weight), AgeWC = wauc(paw, te$T2DM, te$Weight)))
}
abl$d_single <- abl$WC - abl$BMI; abl$d_age <- abl$AgeWC - abl$AgeBMI
write.csv(abl, file.path(out_dir, "ablation_repeated_splits.csv"), row.names = FALSE)
for (v in c("BMI","WC","AgeBMI","AgeWC")) cat(sprintf("%-7s %s\n", v, q(abl[[v]])))
cat(sprintf("WC only > BMI only in %d of 100 splits; mean difference %.3f (middle 95%%: %.3f to %.3f)\n",
            sum(abl$d_single > 0), mean(abl$d_single), quantile(abl$d_single, .025), quantile(abl$d_single, .975)))
cat(sprintf("Age+WC > Age+BMI in %d of 100 splits; mean difference %.3f (middle 95%%: %.3f to %.3f)\n",
            sum(abl$d_age > 0), mean(abl$d_age), quantile(abl$d_age, .025), quantile(abl$d_age, .975)))

# Figure 6: paired WC minus BMI differences across splits
dd <- data.frame(Comparison = rep(c("WC only minus BMI only", "Age + WC minus Age + BMI"), each = 100),
                 Diff = c(abl$d_single, abl$d_age))
dd$Comparison <- factor(dd$Comparison, levels = c("WC only minus BMI only", "Age + WC minus Age + BMI"))
pref <- data.frame(Comparison = factor(c("WC only minus BMI only", "Age + WC minus Age + BMI"), levels = levels(dd$Comparison)),
                   Diff = c(0.7648 - 0.6451, 0.8351 - 0.8085))
p6 <- ggplot(dd, aes(Comparison, Diff)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
  geom_boxplot(width = 0.45, outlier.shape = NA, fill = "#cfe0f1") +
  geom_jitter(width = 0.1, alpha = 0.35, size = 1.2, color = "#1f4e79") +
  geom_point(data = pref, shape = 23, size = 4, fill = "#c0392b") +
  labs(x = NULL, y = "Difference in survey-weighted AUROC",
       title = "Waist circumference vs. BMI across 100 random splits (XGBoost)",
       subtitle = "Above zero = waist circumference better. Red diamond = Nam & Lee (2026)") +
  theme_classic(base_size = 13)
ggsave(file.path(out_dir, "fig6_wc_vs_bmi_splits.png"), p6, width = 8, height = 5.5, dpi = 150)

# Figure 7: odds ratio forest plot, this study vs original
orf <- data.frame(
  Predictor = rep(c("Age (per year)", "WC (per cm)", "BMI (per kg/m2)"), 3),
  Source = rep(c("This study, weights only", "This study, strata + PSU", "Nam & Lee (2026)"), each = 3),
  OR = c(exp(coef(weighted_glm))[c("Age","WC","BMI")], exp(coef(complex_glm))[c("Age","WC","BMI")], 1.058, 1.062, 0.954),
  lo = c(exp(confint(weighted_glm))[c("Age","WC","BMI"), 1], exp(confint(complex_glm))[c("Age","WC","BMI"), 1], 1.050, 1.046, 0.920),
  hi = c(exp(confint(weighted_glm))[c("Age","WC","BMI"), 2], exp(confint(complex_glm))[c("Age","WC","BMI"), 2], 1.066, 1.078, 0.988))
orf$Predictor <- factor(orf$Predictor, levels = rev(c("Age (per year)", "WC (per cm)", "BMI (per kg/m2)")))
orf$Source <- factor(orf$Source, levels = c("This study, weights only", "This study, strata + PSU", "Nam & Lee (2026)"))
p7 <- ggplot(orf, aes(OR, Predictor, color = Source)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray40") +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.25, position = position_dodge(width = 0.6)) +
  geom_point(size = 2.6, position = position_dodge(width = 0.6)) +
  scale_color_manual(values = c("#1f4e79", "#6fa8dc", "#c0392b")) +
  labs(x = "Odds ratio (95% CI), mutually adjusted", y = NULL, color = NULL,
       title = "Survey-weighted logistic regression: this study vs. original") +
  theme_classic(base_size = 13) + theme(legend.position = "bottom")
ggsave(file.path(out_dir, "fig7_odds_ratios.png"), p7, width = 8, height = 4.5, dpi = 150)

# Figure 8: cohort flow diagram
steps <- data.frame(y = 5:1,
  lab = c("NHANES 2017-2018 participants\nn = 9,254",
          "Linked across DEMO, BMX and DIQ files\nn = 8,366",
          "Adults aged 18 or older\nn = 5,533",
          "BMI and waist circumference measured\nn = 5,175",
          "Definite diabetes status: final cohort\nn = 5,015 (764 with diabetes, 4,251 without)"))
excl <- data.frame(y = c(4.5, 3.5, 2.5, 1.5),
  lab = c("Excluded: not in all three files (n = 888)", "Excluded: under 18 (n = 2,833)",
          "Excluded: missing BMI or WC (n = 358)", "Excluded: borderline, refused or unknown (n = 160)"))
p8 <- ggplot() +
  geom_segment(aes(x = 0, xend = 0, y = 4.75, yend = 1.25), arrow = arrow(length = unit(0.2, "cm")), color = "gray30") +
  geom_segment(data = excl, aes(x = 0, xend = 0.45, y = y, yend = y), color = "gray30") +
  geom_label(data = steps, aes(x = 0, y = y, label = lab), size = 3.6, label.padding = unit(0.45, "lines"), fill = "#eaf2fa") +
  geom_label(data = excl, aes(x = 0.45, y = y, label = lab), hjust = 0, size = 3.2, label.padding = unit(0.35, "lines"), fill = "white") +
  xlim(-1.1, 2.2) + ylim(0.6, 5.4) + theme_void() +
  labs(title = "Cohort selection (identical to the original study at every step)")
ggsave(file.path(out_dir, "fig8_cohort_flow.png"), p8, width = 8.5, height = 6, dpi = 150)

sink(); close(log_con)
cat("DONE. Results saved in", out_dir, "\n")
