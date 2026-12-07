output "gpu_box_id" {
  value = aws_instance.gpu_box.id
}

output "gpu_box_public_ip" {
  value = aws_instance.gpu_box.public_ip
}

output "gpu_box_private_ip" {
  value = aws_instance.gpu_box.private_ip
}

output "load_generator_id" {
  value = aws_instance.load_generator.id
}

output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}
