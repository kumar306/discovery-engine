variable "region" {
  type    = string
  default = "us-east-1"
}

variable "availability_zone" {
  type    = string
  default = "us-east-1a"
}

# one T4 gpu, 4 vCPU, 16 GiB: the cheapest box with an nvidia gpu that runs the whole hot path
variable "gpu_instance_type" {
  type    = string
  default = "g4dn.xlarge"
}

# generates the load from outside the system under test, in the same zone
variable "load_generator_instance_type" {
  type    = string
  default = "c7i.large"
}

# the owner's public address, the only place outside the vpc that may call the query service
variable "owner_cidr" {
  type = string
}

# where the budget alerts go; set in terraform.tfvars, which is never committed
variable "alert_email" {
  type      = string
  sensitive = true
  default   = ""
}

# the owner's hard cap for the session, in dollars
variable "budget_usd" {
  type    = string
  default = "15"
}

# the hard cap: each box powers off and terminates this many hours after it starts
variable "max_hours" {
  type    = number
  default = 5
}
